/**
 * @file test_fit.cpp
 * @brief Analytical checks for weighted fits, uncertain features and fit
 * diagnostics.
 * @author Watson
 */
#include <cassert>
#include <cmath>
#include <numbers>
#include <vctk/vctk.hpp>
using Eigen::MatrixXd;

/// Two active components force the exceptional path through a parallel region.
void test_execution() {
  MatrixXd x(4, 1), seed = MatrixXd::Zero(4, 2);
  x << -5., -4., 5., 4.;
  seed.topRows(2).col(0).setOnes();
  seed.bottomRows(2).col(1).setOnes();
  vctk::FitOptions opts;
  opts.max_components = 2;
  opts.n_threads = 2;
  auto parallel = vctk::fit_vdp(x, opts, {.initial = &seed});
  assert(parallel);
  opts.execution = vctk::Execution::serial;
  auto serial = vctk::fit_vdp(x, opts, {.initial = &seed});
  assert(serial && serial->diagnostics.peak_threads == 1);
  assert(serial->responsibilities.isApprox(parallel->responsibilities));
  assert(std::abs(serial->diagnostics.objective -
                  parallel->diagnostics.objective) < 1.e-10);
  x(2, 0) = 1.e200;
  x(3, 0) = -1.e200;
  opts.execution = vctk::Execution::automatic;
  auto overflow = vctk::fit_vdp(x, opts, {.initial = &seed});
  assert(!overflow &&
         overflow.error().code == vctk::ErrorCode::NumericalFailure);
}

/// A split that will immediately be pruned must not cause an endless cycle.
void test_pruning() {
  MatrixXd x(40, 1);
  for (int i = 0; i < 40; ++i)
    x(i, 0) = (i < 28 ? -1. : 1.) + .15 * (i % 7 - 3);
  vctk::FitOptions options;
  options.max_components = 2;
  options.pruning_cutoff = 16.;
  auto fit = vctk::fit_vdp(x, options);
  assert(fit && fit->model.size() == 1 &&
         fit->diagnostics.effective_counts(0) == 40.);
}

/// @brief Check split refinement, scoring and finalization against expanded
/// data.
void test_weighted_uncertain_split() {
  constexpr int rows = 40;
  MatrixXd x(rows, 2), repeated(2 * rows, 2);
  std::vector<double> weights;
  std::vector<MatrixXd> cov, expanded;
  int j = 0;
  for (int i = 0; i < rows; ++i) {
    x.row(i) << (i < rows / 2 ? -6. : 6.) + .05 * (i % 5), .1 * (i % 7);
    cov.push_back((1 + i % 3) * .01 * MatrixXd::Identity(2, 2));
    const int copies = i % 2 ? 3 : 1;
    weights.push_back(copies);
    for (int r = 0; r < copies; ++r) {
      repeated.row(j++) = x.row(i);
      expanded.push_back(cov.back());
    }
  }
  vctk::FitOptions o;
  o.max_components = 2;
  o.split_evaluate_iters = 2;
  auto a = vctk::fit_vdp(x, o, {.weights = weights, .covariances = cov});
  auto b = vctk::fit_vdp(repeated, o, {.covariances = expanded});
  assert(a && b && a->model.size() == 2 && b->model.size() == 2);
  assert(a->diagnostics.accepted_splits == 1 && a->diagnostics.converged);
  assert(std::abs(a->diagnostics.objective - b->diagnostics.objective) < 1.e-9);
  assert(a->model.moments().mean.isApprox(b->model.moments().mean));
  assert(a->model.moments().covariance.isApprox(b->model.moments().covariance));
  assert(a->diagnostics.effective_counts.isApprox(
      a->responsibilities.transpose() *
      Eigen::Map<Eigen::VectorXd>(weights.data(), rows)));
}

/// @brief Keep the high-dimensional diagonal fit and prediction path compact.
/// Each feature sees ±1, so posterior rate/shape is exactly one.
void test_diagonal_export() {
  constexpr Eigen::Index d = 4096;
  MatrixXd x = MatrixXd::Ones(2, d);
  x.row(0).setConstant(-1.);
  const auto fit = vctk::fit_dgmm(x, {.max_components = 1});
  assert(fit && fit->model.is_diagonal());
  const auto &model = fit->model;
  const auto &variances = model.diagonal_variances();
  assert(variances.rows() == 1 && variances.cols() == d);
  assert(variances.isOnes() && model.mean().isZero());
  const double expected = -0.5 * d * (1. + std::log(2. * std::numbers::pi));
  assert(std::abs(model.score(x).value() - expected) < 1.e-7);
  assert(model.predict(x).value().isZero());
  assert(model.responsibilities(x).value().isOnes());
}

/// @brief Run the analytical single-component cases and fit regressions.
int main() {
  test_diagonal_export();
  test_weighted_uncertain_split();
  test_execution();
  test_pruning();
  MatrixXd x(2, 1), repeated(3, 1);
  x << -1, 2;
  repeated << -1, 2, 2;
  vctk::FitOptions opts;
  opts.max_components = 1;
  opts.record_history = true;
  const double frequencies[] = {1., 2.};
  auto a = vctk::fit_vdp(x, opts, {.weights = frequencies});
  auto b = vctk::fit_vdp(repeated, opts);
  assert(a && b && a->model.size() == 1);
  assert(std::abs(a->model.means()(0, 0) - .75) < 1e-12);
  assert(a->model.covariances()[0].isApprox(b->model.covariances()[0]));
  assert(std::abs(a->diagnostics.objective - b->diagnostics.objective) < 1e-10);
  assert(a->diagnostics.converged && a->diagnostics.history.size() >= 2);
  assert(a->diagnostics.effective_counts[0] == 3.);
  std::vector<MatrixXd> cov(2, MatrixXd::Constant(1, 1, .4));
  auto u = vctk::fit_vdp(x, opts, {.weights = frequencies, .covariances = cov});
  assert(u && std::abs(u->model.covariances()[0](0, 0) -
                       a->model.covariances()[0](0, 0) - .3) < 1e-12);
  opts.max_iterations = 1;
  auto g = vctk::fit_bgmm(x, opts);
  assert(g && !g->diagnostics.converged && g->diagnostics.iterations == 1);
  assert(vctk::fit_dgmm(x, opts));
  auto bad = vctk::fit_bemm(x, opts);
  assert(!bad && bad.error().code == vctk::ErrorCode::InvalidArgument);
  auto exp = vctk::fit_bemm(x.cwiseAbs(), opts);
  assert(exp && exp->model.rates(0, 0) == .75);
  const double neg[] = {1., -1.};
  assert(!vctk::fit_vdp(x, opts, {.weights = neg}));
  assert(!vctk::fit_dgmm(x, opts, {.covariances = cov}));
  opts.max_components = 2;
  MatrixXd seed = MatrixXd::Identity(2, 2);
  const auto diagonal = vctk::fit_dgmm(x, opts, {.initial = &seed});
  assert(diagonal && diagonal->model.is_diagonal());
  assert(diagonal->model.diagonal_variances().rows() == 2);
  assert(diagonal->model.diagonal_variances().cols() == 1);
  auto warm = vctk::fit_vdp(x, opts, {.initial = &seed});
  assert(warm && warm->model.size() == 2);
  assert(warm->diagnostics.effective_counts.isApprox(
      warm->responsibilities.colwise().sum().transpose()));
  seed(0, 1) = .4;
  assert(!vctk::fit_vdp(x, opts, {.initial = &seed}));
  opts.max_iterations = 0;
  assert(!vctk::fit_vdp(x, opts));
}
