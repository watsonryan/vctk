/**
 * @file cluster.cpp
 * @brief Validate fit requests and coordinate inference, model selection and
 * publication.
 * @author Watson
 */
#include "inference/search.hpp"
#include "inference/solver.hpp"
#include <iostream>

namespace vctk::detail {
namespace {
void validate_opts(const VbemOptions &opts) {
  if (opts.posterior_policy != PosteriorPolicy::terminal &&
      opts.posterior_policy != PosteriorPolicy::consistent)
    throw std::invalid_argument("Invalid posterior policy");
  if (opts.posterior_callback &&
      (opts.sparse || opts.posterior_policy != PosteriorPolicy::consistent))
    throw std::invalid_argument("Snapshots require a dense consistent fit");
  if (!std::isfinite(opts.converge) || opts.converge <= 0.0)
    throw std::invalid_argument("converge must be finite and > 0");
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
  if (!std::isfinite(opts.prune_zero_cutoff) || opts.prune_zero_cutoff <= 0.0)
    throw std::invalid_argument("prune_zero_cutoff must be finite and > 0");
  if (!std::isfinite(opts.min_split_improvement) ||
      opts.min_split_improvement < 0.0)
    throw std::invalid_argument(
        "min_split_improvement must be finite and >= 0");

  const auto limit = [](int cap) { return cap == -1 || cap >= 1; };
  if (!limit(opts.max_clusters) || !limit(opts.max_vbem_iters))
    throw std::invalid_argument("Fit limits must be positive or -1");
  if (!std::isfinite(opts.absolute_tolerance) || opts.absolute_tolerance < 0.)
    throw std::invalid_argument("Invalid absolute tolerance");
}

template <Component C>
void validate(const Batch &data, const MatrixXd *initial, double prior,
              const VbemOptions &opts) {
  validate_opts(opts);
  const auto &x = data.x;
  if (x.rows() < 1 || x.cols() < 1 ||
      x.rows() > std::numeric_limits<int>::max() || !x.allFinite())
    throw std::invalid_argument(
        "Expected a finite nonempty observation matrix within index range");
  if (!std::isfinite(prior) || prior <= 0.)
    throw std::invalid_argument("Invalid component prior");
  if constexpr (std::same_as<C, distributions::ExpGamma>)
    if ((x.array() < 0.).any())
      throw std::invalid_argument("BEMM expects nonnegative observations");
  if constexpr (!std::same_as<C, distributions::GaussWish>)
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
       (opts.max_clusters > 0 && initial->cols() > opts.max_clusters) ||
       !initial->allFinite() || (initial->array() < 0.).any() ||
       (initial->rowwise().sum().array() - 1.).abs().maxCoeff() > 1.e-10))
    throw std::invalid_argument("Warm start needs normalized N by K "
                                "probabilities within component limits");
}
} // namespace

template <class W, class C>
double solve(Eigen::Ref<const MatrixXd> x, MatrixXd &q, W &w, std::vector<C> &c,
             double prior, const VbemOptions &o, const char *name,
             FitInputs inputs, FitDiagnostics &report, bool record) {
  const Batch data{x, inputs.weights, inputs.covariances};
  validate<C>(data, inputs.initial, prior, o);
  Solver solver{prior, o, report, record};
  Workspace work;
  std::vector<int> tally;
  if (inputs.initial)
    q = *inputs.initial;
  else
    q.setOnes(x.rows(), 1);
  const bool consistent = o.posterior_policy == PosteriorPolicy::consistent;
  const char *phase = "vbem";
  ErrorCode code = ErrorCode::NumericalFailure;
  double f = std::numeric_limits<double>::infinity();
  // Remember the incumbent so a rejected split cannot repeat after pruning
  // and refitting the same model. The terminal policy keeps its old search.
  double incumbent = std::numeric_limits<double>::infinity();
  Index incumbent_size = 0;
  std::string message;
  try {
    for (;; ++solver.pass) {
      bool pruned = false, changed;
      do {
        phase = "vbem";
        code = ErrorCode::NumericalFailure;
        f = solver.iterate(data, q, w, c, o.max_vbem_iters, work, true);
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
    if constexpr (std::same_as<C, distributions::GaussWish>) {
      if (o.posterior_callback) {
        phase = "posterior_callback";
        code = ErrorCode::CallbackFailure;
        PosteriorSnapshot snapshot{
            q, std::move(work.parameter_q), w.getNk().matrix(), {}, {}, f};
        for (const auto &component : c) {
          snapshot.means.emplace_back(component.getmean().transpose());
          snapshot.covariances.push_back(component.getcov());
        }
        o.posterior_callback(snapshot);
      }
    }
    phase = "finalize";
    code = ErrorCode::NumericalFailure;
    return consistent ? finalize(data, q, w, c, o, solver.executor) : f;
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
  ErrorContext context{name, phase,  solver.pass, static_cast<int>(c.size()),
                       f,    message};
  if (o.error_callback)
    try {
      o.error_callback(context);
    } catch (...) {
    }
  context.message = "[" + context.algorithm + "][" + context.phase +
                    "][outer_iter=" + std::to_string(context.outer_iteration) +
                    "][clusters=" + std::to_string(context.clusters) + "] " +
                    context.message;
  throw RuntimeError(code, std::move(context));
}

// Provide the same four specializations to both public adapters, including
// builds in which the compiler inlines every call from this file.
template double solve<distributions::StickBreak, distributions::GaussWish>(
    Eigen::Ref<const MatrixXd>, MatrixXd &, distributions::StickBreak &,
    std::vector<distributions::GaussWish> &, double, const VbemOptions &,
    const char *, FitInputs, FitDiagnostics &, bool);
template double solve<distributions::Dirichlet, distributions::GaussWish>(
    Eigen::Ref<const MatrixXd>, MatrixXd &, distributions::Dirichlet &,
    std::vector<distributions::GaussWish> &, double, const VbemOptions &,
    const char *, FitInputs, FitDiagnostics &, bool);
template double solve<distributions::Dirichlet, distributions::NormGamma>(
    Eigen::Ref<const MatrixXd>, MatrixXd &, distributions::Dirichlet &,
    std::vector<distributions::NormGamma> &, double, const VbemOptions &,
    const char *, FitInputs, FitDiagnostics &, bool);
template double solve<distributions::Dirichlet, distributions::ExpGamma>(
    Eigen::Ref<const MatrixXd>, MatrixXd &, distributions::Dirichlet &,
    std::vector<distributions::ExpGamma> &, double, const VbemOptions &,
    const char *, FitInputs, FitDiagnostics &, bool);
} // namespace vctk::detail

namespace vctk {
namespace {
/// @brief Commit all caller-owned outputs only after successful finalization.
template <class W, class C>
double publish(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q, W &w,
               std::vector<C> &c, double prior, const VbemOptions &options,
               const char *name, FitInputs inputs = {}) {
  Eigen::MatrixXd assignments;
  W weights;
  std::vector<C> clusters;
  FitDiagnostics report;
  const double f = detail::solve(x, assignments, weights, clusters, prior,
                                 options, name, inputs, report, false);
  q = std::move(assignments);
  w = std::move(weights);
  c = std::move(clusters);
  return f;
}
} // namespace

double learnVDP(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q,
                distributions::StickBreak &w,
                std::vector<distributions::GaussWish> &c, double prior,
                const VbemOptions &options) {
  return publish(x, q, w, c, prior, options, "learnVDP");
}
double learnBGMM(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q,
                 distributions::Dirichlet &w,
                 std::vector<distributions::GaussWish> &c, double prior,
                 const VbemOptions &options) {
  return publish(x, q, w, c, prior, options, "learnBGMM");
}
double learnDGMM(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q,
                 distributions::Dirichlet &w,
                 std::vector<distributions::NormGamma> &c, double prior,
                 const VbemOptions &options) {
  return publish(x, q, w, c, prior, options, "learnDGMM");
}
double learnBEMM(Eigen::Ref<const Eigen::MatrixXd> x, Eigen::MatrixXd &q,
                 distributions::Dirichlet &w,
                 std::vector<distributions::ExpGamma> &c, double prior,
                 const VbemOptions &options) {
  return publish(x, q, w, c, prior, options, "learnBEMM");
}

double learnVDPUncertain(Eigen::Ref<const Eigen::MatrixXd> x,
                         const std::vector<Eigen::MatrixXd> &cov,
                         Eigen::MatrixXd &q, distributions::StickBreak &w,
                         std::vector<distributions::GaussWish> &c, double prior,
                         const VbemOptions &options) {
  distributions::detail::validate_sample_covariance(x, cov);
  return publish(x, q, w, c, prior, options, "learnVDPUncertain",
                 {.covariances = cov});
}
} // namespace vctk
