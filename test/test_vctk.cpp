/**
 * @file test_vctk.cpp
 * @brief Verify assignment invariants, split schedules and fit errors.
 * @author Watson
 */
#include <cassert>
#include <cmath>
#include <concepts>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include <vctk/vctk.hpp>

namespace {

using Eigen::MatrixXd;
using vctk::ErrorCode;
using vctk::Execution;
using vctk::FitOptions;

/// @brief Verify finite normalized assignments for every observation.
void assert_prob_rows(const MatrixXd &qZ) {
  assert(qZ.allFinite() && (qZ.array() >= 0.).all());
  for (Eigen::Index i = 0; i < qZ.rows(); ++i) {
    const double s = qZ.row(i).sum();
    assert(std::isfinite(s));
    assert(std::abs(s - 1.0) < 1e-6);
  }
}

/// @brief Construct a small two-group Gaussian fixture.
MatrixXd make_gauss_data() {
  MatrixXd X(8, 2);
  X << -2.0, -2.1, -1.9, -2.0, -2.2, -1.8, -1.7, -2.3, // cluster A
      2.0, 2.1, 1.9, 2.2, 2.3, 1.8, 2.1, 1.7;          // cluster B
  return X;
}

/// @brief Construct positive observations for exponential components.
MatrixXd make_nonneg_data() {
  MatrixXd X(8, 2);
  X << 0.2, 0.3, 0.4, 0.3, 0.25, 0.35, 0.45, 0.4, 2.0, 2.2, 2.1, 2.3, 2.4, 1.9,
      2.2, 2.0;
  return X;
}

/// @brief Check dimensions, probabilities and posterior diagnostics.
template <class Model>
void assert_common(const vctk::Result<vctk::FitResult<Model>> &fit,
                   Eigen::Index rows) {
  assert(fit);
  const auto &q = fit->responsibilities;
  const auto &info = fit->diagnostics;
  assert(std::isfinite(info.objective));
  assert(q.rows() == rows && q.cols() > 0);
  assert_prob_rows(q);
  assert(info.parameter_counts.size() == q.cols());
  assert(info.effective_counts.size() == q.cols());
  assert(info.expected_log_weights.size() == q.cols());
  assert(info.expected_log_weights.allFinite());
  if constexpr (std::same_as<Model, vctk::GaussianMixture>) {
    assert(fit->model.size() == q.cols());
  } else {
    assert(fit->model.weights.size() == q.cols());
    assert(fit->model.rates.rows() == q.cols());
    assert(fit->model.rates.allFinite() &&
           (fit->model.rates.array() > 0.).all());
  }
}

/// @brief Exercise all four learners and the explicit worker budget.
void test_learners() {
  const MatrixXd x = make_gauss_data();
  FitOptions opts;
  opts.max_components = 4;
  opts.max_iterations = 50;
  opts.split_refine_iters = 10;
  assert_common(vctk::fit_vdp(x, opts), x.rows());
  assert_common(vctk::fit_bgmm(x, opts), x.rows());
  const auto diagonal = vctk::fit_dgmm(x, opts);
  assert_common(diagonal, x.rows());
  assert(diagonal->model.is_diagonal());
  const auto positive = make_nonneg_data();
  assert_common(vctk::fit_bemm(positive, opts), positive.rows());
  opts.n_threads = 2;
  const auto limited = vctk::fit_vdp(x, opts);
  assert_common(limited, x.rows());
  assert(limited->diagnostics.peak_threads <= 2);
}

/// @brief Check that observation uncertainty changes scatter and invalid rows
/// never reach observers.
void test_uncertain_observations() {
  const auto x = make_gauss_data();
  std::vector<MatrixXd> covariance(x.rows(), MatrixXd::Identity(2, 2));
  FitOptions opts;
  opts.max_components = 1;
  const auto plain = vctk::fit_vdp(x, opts);
  assert_common(plain, x.rows());
  int calls = 0;
  opts.posterior_callback = [&](const vctk::PosteriorSnapshot &snapshot) {
    ++calls;
    assert(snapshot.responsibilities.isOnes());
    assert(snapshot.parameter_responsibilities.isOnes());
    assert(snapshot.effective_counts[0] == x.rows());
    assert(snapshot.means.size() == 1 && snapshot.covariances.size() == 1);
  };
  const auto fit = vctk::fit_vdp(x, opts, {.covariances = covariance});
  assert_common(fit, x.rows());
  // Eight identity covariances divided by 2 + 8 posterior degrees of freedom.
  const auto &baseline = plain->model.covariances().front();
  assert(fit->model.covariances().front().isApprox(
      baseline + 0.8 * MatrixXd::Identity(2, 2)));
  assert(calls == 1);
  covariance[3](0, 0) = -1.;
  const auto rejected = vctk::fit_vdp(x, opts, {.covariances = covariance});
  assert(!rejected && rejected.error().code == ErrorCode::InvalidArgument);
  assert(calls == 1 && fit->responsibilities.isOnes());
}

/// @brief Reject negative exponential data and nonfinite Gaussian features.
void test_invalid_data() {
  MatrixXd x(2, 1);
  x << -1., .1;
  const auto negative = vctk::fit_bemm(x);
  assert(!negative && negative.error().code == ErrorCode::InvalidArgument);
  for (double invalid : {std::numeric_limits<double>::infinity(),
                         std::numeric_limits<double>::quiet_NaN()}) {
    auto gaussian = make_gauss_data();
    gaussian(2, 1) = invalid;
    const auto fit = vctk::fit_vdp(gaussian);
    assert(!fit && fit.error().code == ErrorCode::InvalidArgument);
  }
}

/// @brief Terminal pruning preserves the previous M-step parameters of the
/// survivor.
void test_partial_pruning_preserves_probabilities() {
  MatrixXd x(40, 1);
  for (int i = 0; i < x.rows(); ++i)
    x(i, 0) = (i < 28 ? -1. : 1.) + .15 * (i % 7 - 3);
  FitOptions opts;
  opts.max_components = 2;
  opts.execution = Execution::serial;
  opts.posterior_policy = vctk::PosteriorPolicy::terminal;
  const auto original = vctk::fit_vdp(x, opts);
  assert_common(original, x.rows());
  assert(original->model.size() == 2);
  Eigen::Index large;
  const double parameter_mass =
      original->diagnostics.parameter_counts.maxCoeff(&large);
  opts.pruning_cutoff = 16.;
  bool pruned = false;
  opts.progress_callback = [&](const vctk::FitProgress &p) {
    pruned |= p.pruned;
    if (p.outer_iteration > 5)
      throw std::logic_error("split and prune did not terminate");
  };
  const auto fit = vctk::fit_vdp(x, opts);
  assert_common(fit, x.rows());
  assert(pruned && fit->model.size() == 1 && fit->responsibilities.isOnes());
  assert(
      fit->model.means().row(0).isApprox(original->model.means().row(large)));
  assert(fit->model.covariances().front().isApprox(
      original->model.covariances()[large]));
  assert(std::abs(fit->diagnostics.parameter_counts(0) - parameter_mass) <
         1.e-8);
  assert(std::abs(fit->diagnostics.effective_counts(0) - x.rows()) < 1.e-8);
}

/// @brief A second full-data evaluation pass accepts the previously rejected
/// split.
void test_split_evaluation_schedule() {
  MatrixXd x(21, 1);
  for (int i = 0; i < 21; ++i)
    x(i, 0) = (i < 14 ? -1.3 : 1.3) + .25 * (i % 7 - 3);
  FitOptions opts;
  opts.execution = Execution::serial;
  opts.max_components = 2;
  opts.split_refine_iters = 2;
  const auto first = vctk::fit_vdp(x, opts);
  assert_common(first, x.rows());
  assert(first->model.size() == 1);
  opts.split_evaluate_iters = 2;
  const auto second = vctk::fit_vdp(x, opts);
  assert_common(second, x.rows());
  assert(second->model.size() == 2);
}

/// @brief Reject malformed fit thresholds, priors and budgets.
void test_invalid_fit_controls() {
  const auto x = make_gauss_data();
  const auto reject = [&](const FitOptions &opts) {
    const auto fit = vctk::fit_vdp(x, opts);
    assert(!fit && fit.error().code == ErrorCode::InvalidArgument);
  };
  for (const double value : {std::numeric_limits<double>::quiet_NaN(),
                             std::numeric_limits<double>::infinity()}) {
    for (const auto field :
         {&FitOptions::tolerance, &FitOptions::absolute_tolerance,
          &FitOptions::fenergy_delta, &FitOptions::zero_cutoff,
          &FitOptions::pruning_cutoff, &FitOptions::prior_width,
          &FitOptions::min_split_improvement}) {
      FitOptions opts;
      opts.max_iterations = 10;
      opts.*field = value;
      reject(opts);
    }
  }
  for (const auto field :
       {&FitOptions::max_iterations, &FitOptions::max_components,
        &FitOptions::split_evaluate_iters, &FitOptions::split_refine_iters,
        &FitOptions::min_split_cluster_obs,
        &FitOptions::min_split_partition_obs}) {
    FitOptions opts;
    opts.*field = 0;
    reject(opts);
  }
}

/// @brief Check sparse activation failures independently of all-component
/// pruning.
void test_empty_support() {
  const auto x = make_gauss_data();
  FitOptions opts;
  opts.sparse = true;
  opts.zero_cutoff = static_cast<double>(x.rows()) + 1.;
  const auto sparse = vctk::fit_vdp(x, opts);
  assert(!sparse && sparse.error().code == ErrorCode::NumericalFailure);

  opts = {};
  opts.max_components = 1;
  const auto initial = vctk::fit_vdp(x, opts);
  assert_common(initial, x.rows());
  const auto before = initial->responsibilities;
  const auto expected_logs = initial->diagnostics.expected_log_weights;
  opts.pruning_cutoff = static_cast<double>(x.rows()) + 1.;
  const auto pruned =
      vctk::fit_vdp(x, opts, {.initial = &initial->responsibilities});
  assert(!pruned && pruned.error().code == ErrorCode::PruneFailure);
  assert(pruned.error().context &&
         pruned.error().context->phase == "split_prune");
  assert(initial->responsibilities == before && initial->model.size() == 1);
  assert(initial->diagnostics.expected_log_weights == expected_logs);
}

/// @brief Verify deterministic assignments and energies in independent serial
/// fits.
void assert_repeatable(const MatrixXd &x, const FitOptions &opts,
                       Eigen::Index expected = 0) {
  const auto a = vctk::fit_vdp(x, opts);
  const auto b = vctk::fit_vdp(x, opts);
  assert_common(a, x.rows());
  assert_common(b, x.rows());
  assert(a->diagnostics.peak_threads == 1 && b->diagnostics.peak_threads == 1);
  assert(a->model.size() == b->model.size());
  if (expected > 0)
    assert(a->model.size() == expected);
  assert(std::abs(a->diagnostics.objective - b->diagnostics.objective) < 1.e-9);
  assert((a->responsibilities - b->responsibilities).norm() < 1.e-9);
}

/// @brief Verify that serial execution overrides the worker limit and recovers
/// two groups.
void test_vdp_repeatability() {
  FitOptions opts;
  opts.max_components = 4;
  opts.max_iterations = 60;
  opts.split_refine_iters = 12;
  opts.execution = Execution::serial;
  opts.n_threads = 4;
  assert_repeatable(make_gauss_data(), opts);

  MatrixXd x(80, 2);
  for (int i = 0; i < 40; ++i) {
    x(i, 0) = -5.0 + 0.03 * i;
    x(i, 1) = -5.0 - 0.02 * i;
    x(40 + i, 0) = 5.0 + 0.02 * i;
    x(40 + i, 1) = 5.0 - 0.03 * i;
  }
  opts.max_iterations = 80;
  opts.split_refine_iters = 10;
  assert_repeatable(x, opts, 2);
}

/// @brief Verify model-selection events and compare the last one to the
/// terminal fit.
void test_progress_callback() {
  const auto x = make_gauss_data();
  FitOptions opts;
  opts.max_components = 4;
  opts.max_iterations = 40;
  opts.split_refine_iters = 8;
  opts.posterior_policy = vctk::PosteriorPolicy::terminal;
  int calls = 0;
  vctk::FitProgress last;
  opts.progress_callback = [&](const vctk::FitProgress &p) {
    assert(p.outer_iteration == calls);
    ++calls;
    last = p;
  };
  const auto fit = vctk::fit_vdp(x, opts);
  assert_common(fit, x.rows());
  assert(calls > 0 && last.clusters == fit->model.size() && !last.split);
  assert(last.free_energy == fit->diagnostics.objective);
  assert(fit->diagnostics.posterior_policy == vctk::PosteriorPolicy::terminal);
}

/// @brief Check that simultaneous callers own independent results.
void test_parallel_independent_runs() {
  const auto runner = [] {
    const auto x = make_gauss_data();
    FitOptions opts;
    opts.max_components = 4;
    opts.max_iterations = 50;
    opts.split_refine_iters = 10;
    opts.n_threads = 2;
    assert_common(vctk::fit_vdp(x, opts), x.rows());
  };
  std::thread t1(runner), t2(runner), t3(runner);
  t1.join();
  t2.join();
  t3.join();
}

/// @brief Keep a previous fit intact when its assignments seed an interrupted
/// fit.
void test_observer_failure() {
  const auto x = make_gauss_data();
  FitOptions opts;
  opts.max_components = 4;
  opts.max_iterations = 50;
  opts.split_refine_iters = 10;
  const auto previous = vctk::fit_vdp(x, opts);
  assert_common(previous, x.rows());
  const auto q = previous->responsibilities;
  const auto logs = previous->diagnostics.expected_log_weights;
  const auto means = previous->model.means();
  int notifications = 0;
  opts.progress_callback = [](const vctk::FitProgress &) {
    throw std::runtime_error("intentional callback failure");
  };
  opts.error_callback = [&](const vctk::ErrorContext &context) {
    ++notifications;
    assert(context.algorithm == "fit_vdp");
    assert(context.phase == "progress_callback");
    throw std::runtime_error("secondary observer failure");
  };
  const auto interrupted =
      vctk::fit_vdp(x, opts, {.initial = &previous->responsibilities});
  assert(!interrupted &&
         interrupted.error().code == ErrorCode::CallbackFailure);
  const auto &error = interrupted.error();
  assert(notifications == 1 && error.context);
  assert(error.context->algorithm == "fit_vdp");
  assert(error.context->phase == "progress_callback");
  assert(error.message.contains("intentional callback failure"));
  assert(previous->responsibilities == q);
  assert(previous->diagnostics.expected_log_weights == logs);
  assert(previous->model.means() == means);
}

} // namespace

/// @brief Run the batch fitting tests.
int main() {
  test_learners();
  test_uncertain_observations();
  test_invalid_data();
  test_split_evaluation_schedule();
  test_invalid_fit_controls();
  test_partial_pruning_preserves_probabilities();
  test_empty_support();
  test_vdp_repeatability();
  test_progress_callback();
  test_parallel_independent_runs();
  test_observer_failure();
  std::cout << "All VCTK algorithm tests passed\n";
}
