/**
 * @file test_uncertainty.cpp
 * @brief Pin error reporting and output ownership for uncertain VDP fits.
 * @author Watson
 */
#include "../src/inference/probabilities.hpp"
#include <cassert>
#include <cmath>
#include <distributions.hpp>
#include <limits>
#include <stdexcept>
#include <vctk/vctk.hpp>
#include <vector>

using Eigen::MatrixXd;
using namespace vctk;

namespace {
/// @brief Exercise the post-E-step checks independently of the normalizer.
void check_assignments() {
  MatrixXd q(2, 2);
  Eigen::VectorXd sums;
  q << 0., 1., .5, .5;
  assert(vctk::detail::validate_assignments(q, sums));
  q(0, 0) = -1.e-13;
  assert(vctk::detail::validate_assignments(q, sums));
  const auto reject = [&] {
    const auto result = vctk::detail::validate_assignments(q, sums);
    assert(!result && result.error().code == ErrorCode::InvalidProbabilities);
  };
  q.row(0) << -.1, 1.1;
  reject();
  q.row(0) << .3, .5;
  reject();
  q(0, 0) = std::numeric_limits<double>::quiet_NaN();
  reject();
  q(0, 0) = std::numeric_limits<double>::infinity();
  reject();
  q.resize(2, 0);
  reject();
}

/// @brief Require a finite likelihood even when the precision would overflow.
void check_small_scale() {
  const MatrixXd x = MatrixXd::Zero(32, 1);
  std::vector<MatrixXd> cov(x.rows(), MatrixXd::Zero(1, 1));
  distributions::GaussWish component(1.e-307, 1);
  component.addobs(Eigen::VectorXd::Ones(x.rows()), x);
  component.update();
  const auto points = component.Eloglike(x);
  assert(points.allFinite());
  assert(component.Eloglike(x, cov) == points);
  cov[0](0, 0) = 1.e-307;
  const auto scores = component.Eloglike(x, cov);
  assert(std::abs(points(0) - scores(0) - 16.5) < 1.e-10);
}

/// @brief A consistent fit must terminate if pruning undoes a proposed split.
void check_pruned_split(int limit) {
  MatrixXd x(40, 1);
  for (int i = 0; i < x.rows(); ++i)
    x(i, 0) = (i < 28 ? -1. : 1.) + .15 * (i % 7 - 3);
  const std::vector<MatrixXd> cov(x.rows(), MatrixXd::Constant(1, 1, .003));
  FitOptions opts;
  opts.execution = Execution::serial;
  opts.max_components = 2;
  opts.max_iterations = limit;
  opts.pruning_cutoff = 16.;
  bool pruned = false;
  opts.progress_callback = [&](const FitProgress &p) {
    assert(p.outer_iteration < 3);
    pruned |= p.pruned;
  };
  const auto fit = fit_vdp(x, opts, {.covariances = cov});
  assert(fit && std::isfinite(fit->diagnostics.objective) && pruned);
  const auto &q = fit->responsibilities;
  assert(q.rows() == x.rows() && q.cols() == 1 && q.isOnes());
  assert(fit->model.size() == 1);
  const auto &info = fit->diagnostics;
  assert(info.parameter_counts.size() == 1 &&
         info.parameter_counts(0) == x.rows());
  assert(info.effective_counts.size() == 1 &&
         info.effective_counts(0) == x.rows());
}

/// @brief Report completed passes and preserve outputs on observer failure.
void check_posterior_failure() {
  MatrixXd x(90, 2);
  std::vector<MatrixXd> cov;
  for (int i = 0; i < x.rows(); ++i) {
    x.row(i) << (i / 30 - 1) * 6. + .02 * (i % 7),
        (i / 30 == 1 ? 5. : -1.) + .15 * (i % 5);
    cov.emplace_back((i % 3 + 1) * .03 * MatrixXd::Identity(2, 2));
  }
  FitOptions opts;
  opts.execution = Execution::serial;
  opts.max_components = 3;
  opts.max_iterations = 100;
  int passes = 0;
  opts.progress_callback = [&](const FitProgress &p) {
    assert(p.outer_iteration == passes);
    ++passes;
  };
  opts.posterior_callback = [](const PosteriorSnapshot &s) {
    assert(s.responsibilities.cols() == 3);
    throw std::runtime_error("observer cancelled");
  };
  ErrorContext observed;
  opts.error_callback = [&](const ErrorContext &ctx) { observed = ctx; };
  const auto before = x;
  const auto fit = fit_vdp(x, opts, {.covariances = cov});
  assert(!fit && fit.error().code == ErrorCode::CallbackFailure);
  assert(fit.error().context);
  const auto &ctx = *fit.error().context;
  assert(ctx.algorithm == "fit_vdp");
  assert(ctx.phase == "posterior_callback");
  assert(passes == 3);
  assert(ctx.outer_iteration == passes);
  assert(observed.outer_iteration == passes);
  assert(observed.message == "observer cancelled");
  assert(x == before);
}

/// @brief Reject snapshots when a complete dense Gaussian posterior is
/// unavailable.
void check_observer_policy() {
  const MatrixXd x = MatrixXd::Ones(8, 1);
  FitOptions opts;
  int calls = 0;
  opts.posterior_callback = [&](const PosteriorSnapshot &) { ++calls; };
  const auto reject = [](const auto &fit) {
    assert(!fit && fit.error().code == ErrorCode::InvalidArgument);
  };
  reject(fit_dgmm(x, opts));
  reject(fit_bemm(x, opts));
  opts.sparse = true;
  reject(fit_vdp(x, opts));
  opts.sparse = false;
  opts.posterior_policy = PosteriorPolicy::terminal;
  reject(fit_vdp(x, opts));
  assert(calls == 0);
}
} // namespace

/// @brief Verify the uncertainty contract and default fit policy.
int main() {
  check_assignments();
  check_small_scale();
  check_pruned_split(1);
  check_pruned_split(100);
  check_posterior_failure();
  check_observer_policy();
  assert(FitOptions{}.posterior_policy == PosteriorPolicy::consistent);
  assert(FitOptions{}.max_iterations == 300);
}
