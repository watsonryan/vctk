/**
 * @file test_vctk.cpp
 * @brief Verify assignment invariants, split schedules and transactional fitting.
 * @author Watson
 */
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#include <Eigen/Dense>

#include "distributions.hpp"
#include "vctk.hpp"

namespace {

using Eigen::MatrixXd;
using Eigen::VectorXd;

/// @brief Verify finite normalized assignments for every observation.
void assert_prob_rows(const MatrixXd &qZ) {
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
      2.0, 2.1, 1.9, 2.2, 2.3, 1.8, 2.1, 1.7;           // cluster B
  return X;
}

/// @brief Construct positive observations for exponential components.
MatrixXd make_nonneg_data() {
  MatrixXd X(8, 2);
  X << 0.2, 0.3, 0.4, 0.3, 0.25, 0.35, 0.45, 0.4, 2.0, 2.2, 2.1, 2.3, 2.4,
      1.9, 2.2, 2.0;
  return X;
}

template <class W>
void assert_common(const MatrixXd &qZ, const W &weights, std::size_t n_clusters,
                   double f) {
  assert(std::isfinite(f));
  assert(qZ.rows() > 0);
  assert(qZ.cols() > 0);
  assert_prob_rows(qZ);
  assert(static_cast<std::size_t>(qZ.cols()) == n_clusters);
  assert(static_cast<std::size_t>(weights.Elogweight().size()) == n_clusters);
}

/// @brief Check dimensions and probabilities for a stick-breaking prior.
void test_vdp() {
  const MatrixXd X = make_gauss_data();

  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 50;
  opts.split_refine_iters = 10;

  const double f = vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert_common(qZ, weights, clusters.size(), f);
}

/// @brief Check the covariance contribution and observer rollback.
void test_uncertain_observations() {
  const auto X = make_gauss_data();
  std::vector<MatrixXd> covariance(X.rows(), MatrixXd::Identity(2, 2));
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd q;
  vctk::VbemOptions opts;
  opts.max_clusters = 1;
  opts.posterior_policy = vctk::PosteriorPolicy::consistent;
  (void)vctk::learnVDP(X, q, weights, clusters, 1., opts);
  const auto baseline = clusters.front().getcov().eval();
  int calls = 0;
  opts.posterior_callback = [&](const vctk::PosteriorSnapshot &snapshot) {
    ++calls;
    assert(snapshot.responsibilities.isOnes());
    assert(snapshot.parameter_responsibilities.isOnes());
    assert(snapshot.effective_counts[0] == X.rows());
    assert(snapshot.means.size() == 1 && snapshot.covariances.size() == 1);
  };
  const auto f = vctk::learnVDPUncertain(X, covariance, q, weights, clusters, 1., opts);
  assert_common(q, weights, clusters.size(), f);
  // Eight identity observation covariances add 8 I to the scatter.
  // The two-dimensional posterior has 2 + 8 degrees of freedom.
  assert(clusters.front().getcov().isApprox(baseline + 0.8 * MatrixXd::Identity(2, 2)));
  assert(calls == 1);
  covariance[3](0, 0) = -1.;
  q.setConstant(42.);
  try {
    (void)vctk::learnVDPUncertain(X, covariance, q, weights, clusters, 1., opts);
  } catch (const std::invalid_argument &) {
    assert(q.isConstant(42.) && calls == 1);
    return;
  }
  throw std::logic_error("accepted an indefinite observation covariance");
}

/// @brief Exercise the per-fit worker limit.
void test_vdp_threads_option() {
  const MatrixXd X = make_gauss_data();

  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 50;
  opts.split_refine_iters = 10;
  opts.n_threads = 2;

  const double f = vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert_common(qZ, weights, clusters.size(), f);
}

/// @brief Check full Gaussian inference with finite Dirichlet weights.
void test_bgmm() {
  const MatrixXd X = make_gauss_data();

  distributions::Dirichlet weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 50;
  opts.split_refine_iters = 10;

  const double f =
      vctk::learnBGMM(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert_common(qZ, weights, clusters.size(), f);
}

/// @brief Check the diagonal Gaussian learner on two features.
void test_dgmm() {
  const MatrixXd X = make_gauss_data();

  distributions::Dirichlet weights;
  std::vector<distributions::NormGamma> clusters;
  MatrixXd qZ;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 50;
  opts.split_refine_iters = 10;

  const double f =
      vctk::learnDGMM(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert_common(qZ, weights, clusters.size(), f);
}

/// @brief Check exponential inference on positive observations.
void test_bemm() {
  const MatrixXd X = make_nonneg_data();

  distributions::Dirichlet weights;
  std::vector<distributions::ExpGamma> clusters;
  MatrixXd qZ;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 50;
  opts.split_refine_iters = 10;

  const double f =
      vctk::learnBEMM(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert_common(qZ, weights, clusters.size(), f);
}

/// @brief Reject negative inputs before attempting an exponential fit.
void test_bemm_rejects_negative_data() {
  MatrixXd X(2, 1);
  X << -1.0, 0.1;

  distributions::Dirichlet weights;
  std::vector<distributions::ExpGamma> clusters;
  MatrixXd qZ;

  bool threw = false;
  try {
    (void)vctk::learnBEMM(X, qZ, weights, clusters);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
}

/// @brief Reject nonfinite features before fitting.
void test_vdp_rejects_nonfinite_data() {
  MatrixXd X(4, 2);
  X << 0.0, 1.0, 2.0, 3.0, 4.0, std::numeric_limits<double>::infinity(), 6.0,
      7.0;

  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;

  bool threw = false;
  try {
    (void)vctk::learnVDP(X, qZ, weights, clusters);
  } catch (const std::invalid_argument &) {
    threw = true;
  }
  assert(threw);
}

/// @brief Check the terminal posterior contract on reduced support.
void test_partial_pruning_preserves_probabilities() {
  MatrixXd X(40, 1);
  for (int i = 0; i < X.rows(); ++i)
    X(i, 0) = (i < 28 ? -1. : 1.) + .15 * (i % 7 - 3);

  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;
  vctk::VbemOptions opts;
  opts.max_clusters = 2;
  opts.deterministic = true;
  // A low threshold retains both clusters. Increasing it must keep the
  // surviving terminal parameter update, even when E-step mass is removed.
  (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert(clusters.size() == 2);
  const auto &large = clusters[0].getN() > clusters[1].getN() ? clusters[0] : clusters[1];
  const auto mean = large.getmean().eval();
  const auto covariance = large.getcov().eval();
  opts.prune_zero_cutoff = 16.;
  bool pruned = false;
  opts.progress_callback = [&](const vctk::LearnProgress &p) {
    pruned |= p.pruned;
    if (p.outer_iteration > 5)
      throw std::logic_error("split and prune did not terminate");
  };
  const double f = vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert(pruned && qZ.cols() == 1);
  assert(clusters.front().getmean().isApprox(mean));
  assert(clusters.front().getcov().isApprox(covariance));
  assert_common(qZ, weights, clusters.size(), f);
  assert(std::abs(weights.getNk().sum() - X.rows()) < 1e-8);
}

// The first full-data update falls short of accepting this split. The
// second succeeds with the same two local refinement passes.
/// @brief Check the historical full-data split budget.
void test_split_evaluation_schedule() {
  MatrixXd X(21, 1);
  for (int i = 0; i < 21; ++i)
    X(i, 0) = (i < 14 ? -1.3 : 1.3) + .25 * (i % 7 - 3);

  vctk::VbemOptions opts;
  opts.deterministic = true;
  opts.max_clusters = 2;
  opts.split_refine_iters = 2;
  const auto fit = [&] {
    distributions::StickBreak weights;
    std::vector<distributions::GaussWish> clusters;
    MatrixXd qZ;
    const double f =
        vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
    assert_common(qZ, weights, clusters.size(), f);
    return clusters.size();
  };
  assert(fit() == 1);
  opts.split_evaluate_iters = 2;
  assert(fit() == 2);
}

/// @brief Reject malformed limits and thresholds.
void test_invalid_fit_controls() {
  const auto X = make_gauss_data();
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ = MatrixXd::Constant(1, 1, 42.);
  for (const auto value : {std::numeric_limits<double>::quiet_NaN(),
                           std::numeric_limits<double>::infinity()}) {
    const auto reject = [&](const vctk::VbemOptions &opts, double prior) {
      try {
        (void)vctk::learnVDP(X, qZ, weights, clusters, prior, opts);
      } catch (const std::invalid_argument &) {
        assert(qZ.size() == 1 && qZ(0, 0) == 42. && clusters.empty());
        return;
      }
      throw std::logic_error("accepted a nonfinite fitting control");
    };
    for (const auto field : {&vctk::VbemOptions::converge,
                             &vctk::VbemOptions::fenergy_delta,
                             &vctk::VbemOptions::zero_cutoff,
                             &vctk::VbemOptions::prune_zero_cutoff,
                             &vctk::VbemOptions::min_split_improvement}) {
      vctk::VbemOptions opts;
      opts.max_vbem_iters = 10;
      opts.*field = value;
      reject(opts, vctk::PRIORVAL);
    }
    reject({}, value);
  }
  vctk::VbemOptions opts;
  opts.split_evaluate_iters = 0;
  try {
    (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  } catch (const std::invalid_argument &) {
    return;
  }
  throw std::logic_error("accepted zero split evaluation iterations");
}

/// @brief Report a failure when sparse selection leaves no component.
void test_empty_sparse_update() {
  const auto X = make_gauss_data();
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;
  vctk::VbemOptions opts;
  opts.sparse = true;
  opts.zero_cutoff = static_cast<double>(X.rows()) + 1.;
  try {
    (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  } catch (const vctk::RuntimeError &e) {
    assert(e.code() == vctk::ErrorCode::NumericalFailure);
    assert(qZ.size() == 0 && clusters.empty());
    return;
  }
  throw std::logic_error("empty sparse update succeeded");
}

/// @brief Exercise rollback when all components would be pruned.
void test_empty_support_preserves_outputs() {
  const auto X = make_gauss_data();
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;
  vctk::VbemOptions opts;
  opts.max_clusters = 1;
  (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  const auto before = qZ;
  const auto old_weights = weights.Elogweight().eval();
  opts.prune_zero_cutoff = static_cast<double>(X.rows()) + 1.;
  try {
    (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  } catch (const vctk::RuntimeError &e) {
    assert(e.code() == vctk::ErrorCode::PruneFailure);
    assert(e.context().phase == "split_prune");
    assert(qZ == before && clusters.size() == 1);
    assert((weights.Elogweight() == old_weights).all());
    return;
  }
  throw std::logic_error("returned empty support");
}

/// @brief Repeat the same serial fit with independent outputs.
void test_vdp_deterministic_repeatable() {
  const MatrixXd X = make_gauss_data();

  distributions::StickBreak w1;
  distributions::StickBreak w2;
  std::vector<distributions::GaussWish> c1;
  std::vector<distributions::GaussWish> c2;
  MatrixXd q1;
  MatrixXd q2;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 60;
  opts.split_refine_iters = 12;
  opts.deterministic = true;
  opts.n_threads = 4; // ignored under deterministic mode

  const double f1 = vctk::learnVDP(X, q1, w1, c1, vctk::PRIORVAL, opts);
  const double f2 = vctk::learnVDP(X, q2, w2, c2, vctk::PRIORVAL, opts);

  assert(std::abs(f1 - f2) < 1.0e-9);
  assert(q1.rows() == q2.rows());
  assert(q1.cols() == q2.cols());
  assert((q1 - q2).norm() < 1.0e-9);
  assert(c1.size() == c2.size());
}

/// @brief Observe a completed model selection pass.
void test_progress_callback_invoked() {
  const MatrixXd X = make_gauss_data();
  distributions::StickBreak weights;
  std::vector<distributions::GaussWish> clusters;
  MatrixXd qZ;

  int calls = 0;
  int last_clusters = 0;
  double last_f = std::numeric_limits<double>::quiet_NaN();

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 40;
  opts.split_refine_iters = 8;
  opts.progress_callback = [&](const vctk::LearnProgress &p) {
    ++calls;
    last_clusters = p.clusters;
    last_f = p.free_energy;
  };

  (void)vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
  assert(calls > 0);
  assert(last_clusters > 0);
  assert(std::isfinite(last_f));
}

/// @brief Resolve two separated groups and repeat the fitted assignments.
void test_vdp_golden_cluster_count() {
  MatrixXd X(80, 2);
  for (int i = 0; i < 40; ++i) {
    X(i, 0) = -5.0 + 0.03 * i;
    X(i, 1) = -5.0 - 0.02 * i;
  }
  for (int i = 0; i < 40; ++i) {
    X(40 + i, 0) = 5.0 + 0.02 * i;
    X(40 + i, 1) = 5.0 - 0.03 * i;
  }
  distributions::StickBreak w1;
  distributions::StickBreak w2;
  std::vector<distributions::GaussWish> c1;
  std::vector<distributions::GaussWish> c2;
  MatrixXd q1;
  MatrixXd q2;

  vctk::VbemOptions opts;
  opts.max_clusters = 4;
  opts.max_vbem_iters = 80;
  opts.split_refine_iters = 10;
  opts.deterministic = true;

  const double f1 = vctk::learnVDP(X, q1, w1, c1, vctk::PRIORVAL, opts);
  const double f2 = vctk::learnVDP(X, q2, w2, c2, vctk::PRIORVAL, opts);
  assert(std::isfinite(f1));
  assert(std::isfinite(f2));
  assert(c1.size() == 2 && c2.size() == 2);
  assert(std::abs(f1 - f2) < 1.0e-9);
  assert((q1 - q2).norm() < 1.0e-9);
}

/// @brief Check independent learn calls with concurrent callers.
void test_parallel_independent_runs() {
  auto runner = []() {
    const MatrixXd X = make_gauss_data();
    distributions::StickBreak weights;
    std::vector<distributions::GaussWish> clusters;
    MatrixXd qZ;
    vctk::VbemOptions opts;
    opts.max_clusters = 4;
    opts.max_vbem_iters = 50;
    opts.split_refine_iters = 10;
    opts.n_threads = 2;
    const double f = vctk::learnVDP(X, qZ, weights, clusters, vctk::PRIORVAL, opts);
    assert(std::isfinite(f));
    assert(!clusters.empty());
  };

  std::thread t1(runner);
  std::thread t2(runner);
  std::thread t3(runner);
  t1.join();
  t2.join();
  t3.join();
}

/// @brief Check unchanged outputs when an observer interrupts fitting.
void test_strong_exception_guarantee_on_callback_throw() {
  const MatrixXd X = make_gauss_data();

  MatrixXd q_before;
  distributions::StickBreak w_before;
  std::vector<distributions::GaussWish> c_before;
  vctk::VbemOptions ok_opts;
  ok_opts.max_clusters = 4;
  ok_opts.max_vbem_iters = 50;
  ok_opts.split_refine_iters = 10;
  (void)vctk::learnVDP(X, q_before, w_before, c_before, vctk::PRIORVAL, ok_opts);

  MatrixXd q = q_before;
  distributions::StickBreak w = w_before;
  std::vector<distributions::GaussWish> c = c_before;

  int error_cb_calls = 0;
  vctk::VbemOptions bad_opts = ok_opts;
  bad_opts.progress_callback = [](const vctk::LearnProgress &) {
    throw std::runtime_error("intentional callback failure");
  };
  bad_opts.error_callback = [&](const vctk::ErrorContext &ctx) {
    ++error_cb_calls;
    assert(ctx.algorithm == "learnVDP");
    assert(ctx.phase == "progress_callback");
  };

  bool threw = false;
  try {
    (void)vctk::learnVDP(X, q, w, c, vctk::PRIORVAL, bad_opts);
  } catch (const vctk::RuntimeError &e) {
    assert(e.code() == vctk::ErrorCode::CallbackFailure);
    threw = true;
  }
  assert(threw);
  assert(error_cb_calls > 0);

  assert(q.rows() == q_before.rows());
  assert(q.cols() == q_before.cols());
  assert((q - q_before).norm() < 1.0e-12);

  const Eigen::ArrayXd ew = w.Elogweight();
  const Eigen::ArrayXd ew_before = w_before.Elogweight();
  assert(ew.size() == ew_before.size());
  assert((ew - ew_before).matrix().norm() < 1.0e-12);
  assert(c.size() == c_before.size());
}

} // namespace

/// @brief Run the transactional learner tests.
int main() {
  test_split_evaluation_schedule();
  test_invalid_fit_controls();
  test_partial_pruning_preserves_probabilities();
  test_empty_sparse_update();
  test_empty_support_preserves_outputs();
  test_vdp();
  test_uncertain_observations();
  test_vdp_threads_option();
  test_bgmm();
  test_dgmm();
  test_bemm();
  test_bemm_rejects_negative_data();
  test_vdp_rejects_nonfinite_data();
  test_vdp_deterministic_repeatable();
  test_progress_callback_invoked();
  test_vdp_golden_cluster_count();
  test_parallel_independent_runs();
  test_strong_exception_guarantee_on_callback_throw();

  std::cout << "All vctk algorithm tests passed\n";
  return 0;
}
