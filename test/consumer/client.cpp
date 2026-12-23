/**
 * @file client.cpp
 * @brief Check C++23, transitive Eigen headers and the installed mixture
 * interface.
 * @author Watson
 */
#include <vctk/vctk.hpp>

#if __has_include(<vctk.hpp>)
#error "The installed package must expose only the modern VCTK fitting API"
#endif

#include <cmath>
#include <numbers>
#include <vector>

/// @brief Exercise observation covariances and the installed posterior
/// observer.
bool check_uncertain_fit(const Eigen::MatrixXd &x) {
  std::vector<Eigen::MatrixXd> cov(x.rows(),
                                   Eigen::MatrixXd::Constant(1, 1, .2));
  vctk::FitOptions options;
  options.arithmetic = vctk::Arithmetic::stable_projected;
  options.max_components = 1;
  bool captured = false;
  options.posterior_callback = [&](const vctk::PosteriorSnapshot &s) {
    captured = s.responsibilities.rows() == x.rows() &&
               s.parameter_responsibilities.rows() == x.rows() &&
               s.effective_counts.size() == 1 &&
               s.effective_counts(0) == x.rows();
  };
  const auto fit = vctk::fit_vdp(x, options, {.covariances = cov});
  return fit && captured && std::isfinite(fit->diagnostics.objective) &&
         fit->model.size() == 1 && fit->responsibilities.rows() == x.rows() &&
         fit->responsibilities.cols() == 1 && fit->responsibilities.isOnes();
}

/// @brief Check point and uncertain fits and the log density of a standard
/// normal.
int main() {
  Eigen::MatrixXd samples(3, 1);
  samples << -1., 0., 1.;
  if (!check_uncertain_fit(samples))
    return 1;
  vctk::FitOptions options;
  options.max_components = 1;
  const auto fit = vctk::fit_vdp(samples, options);
  if (!fit || fit->model.size() != 1 || !fit->responsibilities.isOnes())
    return 1;

  const auto normal = vctk::GaussianMixture::create(
      Eigen::VectorXd::Ones(1), Eigen::MatrixXd::Zero(1, 1),
      {Eigen::MatrixXd::Identity(1, 1)});
  if (!normal)
    return 1;
  const auto score = normal->score(Eigen::MatrixXd::Zero(1, 1));
  return !score || !std::isfinite(*score) ||
         std::abs(*score + 0.5 * std::log(2.0 * std::numbers::pi)) > 1e-12;
}
