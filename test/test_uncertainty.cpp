/**
 * @file test_uncertainty.cpp
 * @brief Pin error reporting and output ownership for uncertain VDP fits.
 * @author Watson
 */
#include "../src/inference/probabilities.hpp"
#include <cassert>
#include <cmath>
#include <limits>
#include <vctk.hpp>
#include <vctk/inference/fit.hpp>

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
  MatrixXd x(40, 1), q;
  for (int i = 0; i < x.rows(); ++i)
    x(i, 0) = (i < 28 ? -1. : 1.) + .15 * (i % 7 - 3);
  const std::vector<MatrixXd> cov(x.rows(), MatrixXd::Constant(1, 1, .003));
  VbemOptions opts;
  opts.deterministic = true;
  opts.max_clusters = 2;
  opts.max_vbem_iters = limit;
  opts.prune_zero_cutoff = 16.;
  opts.posterior_policy = PosteriorPolicy::consistent;
  bool pruned = false;
  opts.progress_callback = [&](const LearnProgress &p) {
    assert(p.outer_iteration < 3);
    pruned |= p.pruned;
  };
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> components;
  const double f = learnVDPUncertain(x, cov, q, weights, components, 1., opts);
  assert(std::isfinite(f) && pruned);
  assert(q.rows() == x.rows() && q.cols() == 1 && q.isOnes());
  assert(components.size() == 1 && components.front().getN() == x.rows());
  assert(weights.getNk().size() == 1 && weights.getNk()(0) == x.rows());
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
  VbemOptions opts;
  opts.deterministic = true;
  opts.max_clusters = 3;
  opts.max_vbem_iters = 100;
  opts.posterior_policy = PosteriorPolicy::consistent;
  int passes = 0;
  opts.progress_callback = [&](const LearnProgress &p) {
    assert(p.outer_iteration == passes);
    ++passes;
  };
  opts.posterior_callback = [](const PosteriorSnapshot &s) {
    assert(s.responsibilities.cols() == 3);
    throw std::runtime_error("observer cancelled");
  };
  ErrorContext observed;
  opts.error_callback = [&](const ErrorContext &ctx) { observed = ctx; };
  MatrixXd q = MatrixXd::Constant(1, 1, 42.);
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> components;
  try {
    (void)learnVDPUncertain(x, cov, q, weights, components, 1., opts);
    assert(false);
  } catch (const RuntimeError &error) {
    const auto &ctx = error.context();
    assert(error.code() == ErrorCode::CallbackFailure);
    assert(ctx.algorithm == "learnVDPUncertain");
    assert(ctx.phase == "posterior_callback");
    assert(passes == 3);
    assert(ctx.outer_iteration == passes);
    assert(observed.outer_iteration == passes);
    assert(observed.message == "observer cancelled");
    assert(q.size() == 1 && q(0, 0) == 42.);
    assert(components.empty());
  }
}
} // namespace

/// @brief Verify the legacy uncertainty contract and the modern fit budget.
int main() {
  check_assignments();
  check_small_scale();
  check_pruned_split(1);
  check_pruned_split(100);
  check_posterior_failure();
  assert(VbemOptions{}.max_vbem_iters == -1);
  assert(FitOptions{}.max_iterations == 300);
}
