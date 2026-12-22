/**
 * @file fit.cpp
 * @brief Convert variational posteriors to queryable mixtures without exposing
 * optimizer state.
 * @author Watson
 */
#include "inference/solver.hpp"
#include <concepts>
#include <vctk/statistics/validation.hpp>

namespace vctk {
namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using namespace distributions;

/// @brief Translate public controls once and keep calibration choices explicit.
VbemOptions controls(const FitOptions &o) {
  if (o.execution != Execution::automatic && o.execution != Execution::serial)
    throw std::invalid_argument("Invalid execution mode");
  VbemOptions s;
  s.max_clusters = o.max_components;
  s.max_vbem_iters = o.max_iterations;
  s.converge = o.tolerance;
  s.n_threads = o.n_threads;
  s.deterministic = o.execution == Execution::serial;
  s.split_refine_iters = o.split_refine_iters;
  s.split_evaluate_iters = o.split_evaluate_iters;
  s.prune_zero_cutoff = o.pruning_cutoff;
  s.min_split_improvement = o.min_split_improvement;
  s.posterior_policy = PosteriorPolicy::consistent;
  return s;
}

template <class C>
using Fit =
    std::conditional_t<std::same_as<C, ExpGamma>, ExponentialFit, GaussianFit>;

template <class W, class C>
Result<Fit<C>> fit(Eigen::Ref<const MatrixXd> x, const FitOptions &options,
                   FitInputs inputs, const char *name) {
  try {
    if (auto valid = validate_covariances(x.rows(), x.cols(), inputs.covariances);
        !valid)
      return std::unexpected(valid.error());
    W weights;
    std::vector<C> clusters;
    MatrixXd q;
    FitDiagnostics report;
    report.objective = detail::solve(
        x, q, weights, clusters, options.prior_width, controls(options), name,
        inputs, report, options.record_history);
    report.effective_counts = weights.getNk().matrix();
    VectorXd mass = report.effective_counts / report.effective_counts.sum();
    MatrixXd parameters(q.cols(), x.cols());
    if constexpr (std::same_as<C, ExpGamma>) {
      for (Eigen::Index i = 0; i < q.cols(); ++i)
        parameters.row(i) = clusters[i].getrate();
      return ExponentialFit{{std::move(mass), std::move(parameters)},
                            std::move(q),
                            std::move(report)};
    } else {
      for (Eigen::Index i = 0; i < q.cols(); ++i)
        parameters.row(i) = clusters[i].getmean();
      auto model = [&] {
        if constexpr (std::same_as<C, NormGamma>) {
          MatrixXd variances(q.cols(), x.cols());
          for (Eigen::Index i = 0; i < q.cols(); ++i)
            variances.row(i) = clusters[i].inverse_expected_precision();
          return GaussianMixture::create_diagonal(
              std::move(mass), std::move(parameters), std::move(variances));
        } else {
          std::vector<MatrixXd> cov;
          cov.reserve(clusters.size());
          for (const auto &component : clusters)
            cov.push_back(component.inverse_expected_precision());
          return GaussianMixture::create(std::move(mass), std::move(parameters),
                                         std::move(cov));
        }
      }();
      if (!model)
        return std::unexpected(
            Error{ErrorCode::NumericalFailure, model.error().message});
      return GaussianFit{std::move(*model), std::move(q), std::move(report)};
    }
  } catch (const std::invalid_argument &e) {
    return std::unexpected(Error{ErrorCode::InvalidArgument, e.what()});
  } catch (const RuntimeError &e) {
    return std::unexpected(Error{e.code(), e.what()});
  }
}
} // namespace

Result<GaussianFit> fit_vdp(Eigen::Ref<const MatrixXd> x,
                            const FitOptions &options, FitInputs inputs) {
  return fit<StickBreak, GaussWish>(x, options, inputs, "fit_vdp");
}
Result<GaussianFit> fit_bgmm(Eigen::Ref<const MatrixXd> x,
                             const FitOptions &options, FitInputs inputs) {
  return fit<Dirichlet, GaussWish>(x, options, inputs, "fit_bgmm");
}
Result<GaussianFit> fit_dgmm(Eigen::Ref<const MatrixXd> x,
                             const FitOptions &options, FitInputs inputs) {
  return fit<Dirichlet, NormGamma>(x, options, inputs, "fit_dgmm");
}
Result<ExponentialFit> fit_bemm(Eigen::Ref<const MatrixXd> x,
                                const FitOptions &options, FitInputs inputs) {
  return fit<Dirichlet, ExpGamma>(x, options, inputs, "fit_bemm");
}
} // namespace vctk
