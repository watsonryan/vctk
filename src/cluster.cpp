/**
 * @file cluster.cpp
 * @brief Validate fit requests and coordinate inference, model selection and
 * publication.
 * @author Watson
 */
#include "inference/historical.hpp"
#include "inference/search.hpp"
#include "inference/solver.hpp"
#include <iostream>
#include <vctk/statistics/validation.hpp>

namespace vctk::detail {
namespace {
void validate_opts(const FitOptions &opts) {
  if (opts.execution != Execution::automatic &&
      opts.execution != Execution::serial)
    throw std::invalid_argument("Invalid execution mode");
  if (opts.posterior_policy != PosteriorPolicy::terminal &&
      opts.posterior_policy != PosteriorPolicy::consistent)
    throw std::invalid_argument("Invalid posterior policy");
  if (opts.posterior_callback &&
      (opts.sparse || opts.posterior_policy != PosteriorPolicy::consistent))
    throw std::invalid_argument("Snapshots require a dense consistent fit");
  if (!std::isfinite(opts.tolerance) || opts.tolerance <= 0.0)
    throw std::invalid_argument("tolerance must be finite and > 0");
  if (!std::isfinite(opts.fenergy_delta) || opts.fenergy_delta < 0.0)
    throw std::invalid_argument("fenergy_delta must be finite and >= 0");
  if (!std::isfinite(opts.zero_cutoff) || opts.zero_cutoff <= 0.0)
    throw std::invalid_argument("zero_cutoff must be finite and > 0");
  if (opts.split_refine_iters < 1)
    throw std::invalid_argument("split_refine_iters must be >= 1");
  if (opts.split_evaluate_iters < 1)
    throw std::invalid_argument("split_evaluate_iters must be >= 1");
  if (opts.n_threads < 0)
    throw std::invalid_argument("n_threads must be >= 0");
  if (opts.min_split_cluster_obs < 2)
    throw std::invalid_argument("min_split_cluster_obs must be >= 2");
  if (opts.min_split_partition_obs < 1)
    throw std::invalid_argument("min_split_partition_obs must be >= 1");
  if (!std::isfinite(opts.pruning_cutoff) || opts.pruning_cutoff <= 0.0)
    throw std::invalid_argument("pruning_cutoff must be finite and > 0");
  if (!std::isfinite(opts.min_split_improvement) ||
      opts.min_split_improvement < 0.0)
    throw std::invalid_argument(
        "min_split_improvement must be finite and >= 0");

  const auto limit = [](int cap) { return cap == -1 || cap >= 1; };
  if (!limit(opts.max_components) || !limit(opts.max_iterations))
    throw std::invalid_argument("Fit limits must be positive or -1");
  if (!std::isfinite(opts.absolute_tolerance) || opts.absolute_tolerance < 0.)
    throw std::invalid_argument("Invalid absolute tolerance");
}

template <Component C>
void validate(const Batch &data, const MatrixXd *initial,
              const FitOptions &opts) {
  validate_opts(opts);
  if constexpr (std::same_as<C, HistoricalGaussian>) {
    if (opts.execution != Execution::serial || opts.sparse ||
        !data.weights.empty() || !data.covariance.empty())
      throw std::invalid_argument(
          "Historical VDP requires serial dense unweighted exact data");
  } else if (opts.arithmetic != Arithmetic::stable &&
             !(std::same_as<C, distributions::GaussWish> &&
               opts.arithmetic == Arithmetic::stable_projected)) {
    throw std::invalid_argument("Unsupported arithmetic policy");
  }
  const auto &x = data.x;
  if (x.rows() < 1 || x.cols() < 1 ||
      x.rows() > std::numeric_limits<int>::max() || !x.allFinite())
    throw std::invalid_argument(
        "Expected a finite nonempty observation matrix within index range");
  if (!std::isfinite(opts.prior_width) || opts.prior_width <= 0.)
    throw std::invalid_argument("Invalid component prior");
  if constexpr (std::same_as<C, distributions::ExpGamma>)
    if ((x.array() < 0.).any())
      throw std::invalid_argument("BEMM expects nonnegative observations");
  if constexpr (!std::same_as<C, distributions::GaussWish> &&
                !std::same_as<C, HistoricalGaussian>)
    if (!data.covariance.empty() || opts.posterior_callback)
      throw std::invalid_argument(
          "Uncertainty and snapshots require Gaussian-Wishart components");
  if (!data.weights.empty() &&
      (data.weights.size() != static_cast<std::size_t>(x.rows()) ||
       (data.frequencies().array() <= 0.).any() ||
       !std::isfinite(data.frequencies().sum())))
    throw std::invalid_argument(
        "Expected one positive finite frequency per row with finite total");
  if (initial &&
      (initial->rows() != x.rows() || initial->cols() < 1 ||
       initial->cols() > x.rows() ||
       (opts.max_components > 0 && initial->cols() > opts.max_components) ||
       !initial->allFinite() || (initial->array() < 0.).any() ||
       (initial->rowwise().sum().array() - 1.).abs().maxCoeff() > 1.e-10))
    throw std::invalid_argument("Warm start needs normalized N by K "
                                "probabilities within component limits");
}
} // namespace

std::unexpected<Error> fit_failure(const FitOptions &options, ErrorCode code,
                                   ErrorContext context) {
  if (options.error_callback) {
    try {
      options.error_callback(context);
    } catch (...) {
      // Observer failures must not hide the original failure.
    }
  }
  auto message = "[" + context.algorithm + "][" + context.phase +
                 "][outer_iter=" + std::to_string(context.outer_iteration) +
                 "][clusters=" + std::to_string(context.clusters) + "] " +
                 context.message;
  return std::unexpected(Error{code, std::move(message), std::move(context)});
}

template <class W, class C>
Result<FittedState<C>> solve(Eigen::Ref<const MatrixXd> x, const FitOptions &o,
                             FitInputs inputs, const char *name) {
  const Batch data{x, inputs.weights, inputs.covariances};
  FittedState<C> state;
  auto &[c, q, report] = state;
  W w;
  report.posterior_policy = o.posterior_policy;
  Solver solver{o, report};
  Workspace work;
  std::vector<int> tally;
  const bool consistent = o.posterior_policy == PosteriorPolicy::consistent;
  const char *phase = "validation";
  ErrorCode code = ErrorCode::InvalidArgument;
  double f = std::numeric_limits<double>::infinity();
  // Remember the incumbent so a rejected split cannot repeat after pruning
  // and refitting the same model. The terminal policy keeps its old search.
  double incumbent = std::numeric_limits<double>::infinity();
  Index incumbent_size = 0;
  std::string message;
  try {
    validate<C>(data, inputs.initial, o);
    if (auto valid = validate_covariances(x.rows(), x.cols(), data.covariance);
        !valid)
      return fit_failure(o, valid.error().code,
                         {name, phase, 0, 0, f, valid.error().message});
    phase = "vbem";
    code = ErrorCode::NumericalFailure;
    if (inputs.initial)
      q = *inputs.initial;
    else
      q.setOnes(x.rows(), 1);
    for (;; ++solver.pass) {
      bool pruned = false, changed;
      do {
        phase = "vbem";
        code = ErrorCode::NumericalFailure;
        f = solver.iterate(data, q, w, c, o.max_iterations, work, true);
        phase = "split_prune";
        code = ErrorCode::PruneFailure;
        changed = prune(data, q, w, c, solver);
        if (changed) {
          if (consistent)
            tally.clear();
          pruned = true;
        }
      } while (consistent && changed);
      code = ErrorCode::SplitFailure;
      const bool stalled =
          consistent && pruned && q.cols() == incumbent_size &&
          incumbent - f <= o.absolute_tolerance +
                               o.min_split_improvement * std::abs(incumbent);
      incumbent = f;
      incumbent_size = q.cols();
      const bool accepted = !stalled && split(data, q, w, c, solver, tally, f,
                                              changed ? nullptr : &work.offset);
      if (o.verbose)
        std::clog << "[" << name << "] pass=" << solver.pass
                  << " clusters=" << c.size() << " free_energy=" << f
                  << " pruned=" << pruned << " split=" << accepted << '\n';
      phase = "progress_callback";
      code = ErrorCode::CallbackFailure;
      if (o.progress_callback)
        o.progress_callback(
            {solver.pass, static_cast<int>(c.size()), f, pruned, accepted});
      if (!accepted)
        break;
      phase = "split_prune";
      if (static_cast<Index>(solver.pass) >= 2 * x.rows())
        throw Failure{ErrorCode::SplitFailure,
                      "Repeated split and prune cycle"};
    }
    ++solver.pass;
    if constexpr (std::same_as<C, distributions::GaussWish> ||
                  std::same_as<C, HistoricalGaussian>) {
      if (o.posterior_callback) {
        phase = "snapshot";
        code = ErrorCode::NumericalFailure;
        PosteriorSnapshot snapshot{std::move(q),
                                   std::move(work.parameter_q),
                                   w.getNk().matrix(),
                                   {},
                                   {},
                                   f};
        snapshot.means.reserve(c.size());
        snapshot.covariances.reserve(c.size());
        for (const auto &component : c) {
          snapshot.means.emplace_back(component.getmean().transpose());
          snapshot.covariances.push_back(component.getcov());
        }
        phase = "posterior_callback";
        code = ErrorCode::CallbackFailure;
        o.posterior_callback(snapshot);
        q = std::move(snapshot.responsibilities);
      }
    }
    phase = "finalize";
    code = ErrorCode::NumericalFailure;
    report.objective =
        consistent ? finalize(data, q, w, c, o, solver.executor) : f;
    report.effective_counts = w.getNk().matrix();
    report.expected_log_weights = w.Elogweight().matrix();
    report.parameter_counts.resize(q.cols());
    for (Index k = 0; k < q.cols(); ++k)
      report.parameter_counts(k) = c[k].getN();
    return state;
  } catch (const Failure &reason) {
    code = reason.code;
    if (code == ErrorCode::InvalidProbabilities)
      phase = "qz_validation";
    if (reason.free_energy)
      f = *reason.free_energy;
    message = reason.message;
  } catch (const std::exception &e) {
    message = e.what();
  } catch (...) {
    message = "Unknown exception";
  }
  return fit_failure(o, code,
                     {name, phase, solver.pass, static_cast<int>(c.size()), f,
                      std::move(message)});
}

// Compile each supported pair once, keeping Eigen kernels out of public
// headers.
template Result<FittedState<HistoricalGaussian>>
solve<HistoricalSticks, HistoricalGaussian>(Eigen::Ref<const MatrixXd>,
                                            const FitOptions &, FitInputs,
                                            const char *);
template Result<FittedState<distributions::GaussWish>>
solve<distributions::StickBreak, distributions::GaussWish>(
    Eigen::Ref<const MatrixXd>, const FitOptions &, FitInputs, const char *);
template Result<FittedState<distributions::GaussWish>>
solve<distributions::Dirichlet, distributions::GaussWish>(
    Eigen::Ref<const MatrixXd>, const FitOptions &, FitInputs, const char *);
template Result<FittedState<distributions::NormGamma>>
solve<distributions::Dirichlet, distributions::NormGamma>(
    Eigen::Ref<const MatrixXd>, const FitOptions &, FitInputs, const char *);
template Result<FittedState<distributions::ExpGamma>>
solve<distributions::Dirichlet, distributions::ExpGamma>(
    Eigen::Ref<const MatrixXd>, const FitOptions &, FitInputs, const char *);
} // namespace vctk::detail
