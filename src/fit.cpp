/**
 * @file fit.cpp
 * @brief Convert variational posteriors to queryable mixtures without exposing
 * optimizer state.
 * @author Watson
 */
#include "inference/historical.hpp"
#include "inference/solver.hpp"
#include <concepts>

namespace vctk {
namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using namespace distributions;

template <class C>
using Fit =
    std::conditional_t<std::same_as<C, ExpGamma>, ExponentialFit, GaussianFit>;

template <class W, class C>
Result<Fit<C>> fit(Eigen::Ref<const MatrixXd> x, const FitOptions &options,
                   FitInputs inputs, const char *name) {
  auto state = detail::solve<W, C>(x, options, inputs, name);
  if (!state)
    return std::unexpected(std::move(state.error()));
  auto &[clusters, q, report] = *state;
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
      return detail::fit_failure(options, ErrorCode::NumericalFailure,
                                 {name, "model",
                                  static_cast<int>(report.accepted_splits + 1),
                                  static_cast<int>(q.cols()), report.objective,
                                  model.error().message});
    return GaussianFit{std::move(*model), std::move(q), std::move(report)};
  }
}
} // namespace

Result<GaussianFit> fit_vdp(Eigen::Ref<const MatrixXd> x,
                            const FitOptions &options, FitInputs inputs) {
  if (options.arithmetic == Arithmetic::historical_vdp)
    return fit<detail::HistoricalSticks, detail::HistoricalGaussian>(
        x, options, inputs, "fit_vdp");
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
