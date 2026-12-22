/**
 * @file test_merge.cpp
 * @brief Batch matching and preservation of mass across truncation.
 * @author Watson
 */
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#include <Eigen/Dense>

#include <merge.hpp>
#include <vctk/vctk.hpp>

namespace {

using Eigen::MatrixXd;
using Eigen::Vector2d;

MatrixXd make_data() {
  MatrixXd X(10, 2);
  X << -2.1, -1.9, -2.0, -2.2, -1.8, -2.1, -2.2, -1.7, -1.9, -2.0, 2.0, 1.9,
      2.1, 2.2, 1.8, 2.0, 2.3, 2.2, 1.9, 2.1;
  return X;
}

void test_merge_from_empty_prior() {
  const MatrixXd X = make_data();

  vctk::FitOptions opts;
  opts.max_components = 6;
  opts.max_iterations = 60;
  opts.split_refine_iters = 10;
  const auto fit = vctk::fit_vdp(X, opts);
  assert(fit);

  const auto gmm = vctk::merge::mergeMixtureModel(X, {}, *fit, 0.05, 8);
  assert(!gmm.empty());

  double wsum = 0.0;
  for (const auto &c : gmm) {
    wsum += c.weight;
    assert(c.mean.size() == X.cols());
    assert(c.cov.rows() == X.cols());
    assert(c.cov.cols() == X.cols());
  }
  assert(std::isfinite(wsum));
  assert(std::abs(wsum - 1.0) < 1e-6);
}

/// @brief Retain weighted component mass independently of physical row count.
void test_diagonal_batch() {
  MatrixXd x(2, 2);
  x << -1, -2, 1, 2;
  const double frequencies[] = {1.5, 1.5};
  const auto fit =
      vctk::fit_dgmm(x, {.max_components = 1}, {.weights = frequencies})
          .value();
  const auto model = vctk::merge::mergeMixtureModel(x, {}, fit, .05, 1);
  assert(model.size() == 1 && model[0].effective_count == 3.);
  assert(model[0].total_obs == 2 && model[0].cov.isDiagonal());
  assert(model[0].cov.diagonal().transpose() == fit.model.diagonal_variances());
  const auto tiny = vctk::fit_dgmm(x.topRows(1)).value();
  assert(
      vctk::merge::mergeMixtureModel(x.topRows(1), {}, tiny, .05, 1).empty());
}

/// @brief Reject shape and numeric inconsistencies before using fit metadata.
void test_invalid_fit() {
  const MatrixXd x = make_data();
  auto fit = vctk::fit_vdp(x, {.max_components = 1}).value();
  const auto rejects = [&](const MatrixXd &batch) {
    try {
      (void)vctk::merge::mergeMixtureModel(batch, {}, fit, .05, 8);
    } catch (const std::invalid_argument &) {
      return;
    }
    throw std::logic_error("accepted invalid merge inputs");
  };
  rejects(x.topRows(1));
  rejects(x.leftCols(1));
  fit.diagnostics.parameter_counts(0) = -1.;
  rejects(x);
  fit.diagnostics.parameter_counts(0) = x.rows();
  fit.responsibilities(0, 0) = std::numeric_limits<double>::quiet_NaN();
  rejects(x);
  fit.responsibilities(0, 0) = 1.;
  fit.diagnostics.parameter_counts.resize(0);
  rejects(x);
}

void test_merge_and_lookup() {
  vctk::merge::MixtureComponent a;
  a.total_obs = 100;
  a.component_obs = 60;
  a.weight = 0.6;
  a.mean = (Eigen::RowVector2d() << -2.0, -2.0).finished();
  a.cov = MatrixXd::Identity(2, 2) * 0.35;

  vctk::merge::MixtureComponent b;
  b.total_obs = 100;
  b.component_obs = 40;
  b.weight = 0.4;
  b.mean = (Eigen::RowVector2d() << 2.0, 2.0).finished();
  b.cov = MatrixXd::Identity(2, 2) * 0.4;

  std::vector<vctk::merge::MixtureComponent> gmm = {a, b};
  const auto picked =
      vctk::merge::getMixtureComponent(gmm, Vector2d(-1.9, -2.1));
  assert((picked.component.mean - a.mean).norm() < 1e-9);

  const auto pruned = vctk::merge::pruneMixtureModel(gmm, 1);
  assert(pruned.size() == 1);
  assert(std::abs(pruned[0].weight - 1.0) < 1e-9);
}

void test_truncation_preserves_mass() {
  using namespace vctk::merge;
  // Integer counts also describe a prior from hard assignments.
  const MixtureComponent kept{10, 6, 0.6, Eigen::RowVectorXd::Zero(1),
                              MatrixXd::Identity(1, 1)};
  const MixtureComponent dropped{10, 4, 0.4,
                                 Eigen::RowVectorXd::Constant(1, 10),
                                 MatrixXd::Identity(1, 1)};
  const auto prior = pruneMixtureModel({kept, dropped}, 1);
  assert(prior.front().weight == 1.0);

  // The current posterior mean is 1, with mass 2. The previous mass is
  // still 6 even though its normalized weight became 1 upon truncation.
  const MatrixXd x = MatrixXd::Constant(2, 1, 1.5);
  const auto fit = vctk::fit_vdp(x, {.max_components = 1}).value();
  const auto result = mergeMixtureModel(x, prior, fit, 0.05, 1);
  assert(result.size() == 1);
  assert(result[0].total_obs == 12 && result[0].component_obs == 8);
  assert(result[0].effective_count == 8.0);
  assert(std::abs(result[0].mean(0) - 0.25) < 1e-12);
  const double variance =
      0.75 + 0.25 * fit.model.covariances().front()(0, 0) + 0.75 * 0.25;
  assert(std::abs(result[0].cov(0, 0) - variance) < 1e-12);
}

void test_fractional_counts() {
  using namespace vctk::merge;
  const MatrixXd x = MatrixXd::Zero(6, 1);
  MatrixXd q(6, 2);
  q.col(0).setConstant(0.4375);
  q.col(1).setConstant(0.5625);
  // One terminal step fits the parameters from q. Its next assignment
  // matrix can have different column sums and must not replace that mass.
  vctk::FitOptions opts;
  opts.max_components = 2;
  opts.max_iterations = 1;
  opts.posterior_policy = vctk::PosteriorPolicy::terminal;
  const auto fit = vctk::fit_vdp(x, opts, {.initial = &q}).value();
  assert(!fit.responsibilities.isApprox(q));
  const auto model = mergeMixtureModel(x, {}, fit, 0.05, 2);
  assert(model.size() == 2);
  assert(model[0].weight == 0.4375 && model[1].weight == 0.5625);
  assert(model[0].component_obs == model[1].component_obs);
  const auto kept = pruneMixtureModel(model, 1);
  assert(kept.front().effective_count == 3.375);
  const auto updated = updateObs(kept, {1});
  assert(updated.front().weight == 1.0 &&
         updated.front().effective_count == 4.375);
}

} // namespace

int main() {
  test_merge_from_empty_prior();
  test_diagonal_batch();
  test_invalid_fit();
  test_merge_and_lookup();
  test_truncation_preserves_mass();
  test_fractional_counts();
  std::cout << "All merge tests passed\n";
  return 0;
}
