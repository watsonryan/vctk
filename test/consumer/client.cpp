/**
 * @file client.cpp
 * @brief Check C++23, transitive Eigen headers and the installed mixture
 * interface.
 * @author Watson
 */
#include <vctk.hpp>
#include <vctk/vctk.hpp>

#include <cmath>
#include <numbers>

/// Exercise AEST's installed uncertainty interface alongside the value API.
bool check_uncertain_fit(const Eigen::MatrixXd &x) {
  std::vector<Eigen::MatrixXd> cov(x.rows(),
                                   Eigen::MatrixXd::Constant(1, 1, .2));
  Eigen::MatrixXd q;
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> components;
  vctk::VbemOptions options;
  options.max_clusters = 1;
  options.posterior_policy = vctk::PosteriorPolicy::consistent;
  bool captured = false;
  options.posterior_callback = [&](const vctk::PosteriorSnapshot &s) {
    captured = s.responsibilities.rows() == x.rows() &&
               s.parameter_responsibilities.rows() == x.rows() &&
               s.effective_counts.size() == 1 &&
               s.effective_counts(0) == x.rows();
  };
  const double f =
      vctk::learnVDPUncertain(x, cov, q, weights, components, 1., options);
  return captured && std::isfinite(f) && components.size() == 1 &&
         q.rows() == x.rows() && q.cols() == 1 && q.isOnes();
}

/// Exercise both fit interfaces and the log density of a standard normal.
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
