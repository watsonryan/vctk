/**
 * @file test_online.cpp
 * @brief Batch equivalence, uncertainty, forgetting, identity and rollback.
 * @author Watson
 */
#include <vctk/statistics/online.hpp>
#include <vctk/statistics/validation.hpp>

#include <cassert>
#include <cmath>
#include <limits>
#include <vector>

namespace {
using Eigen::MatrixXd;
using Eigen::VectorXd;
using vctk::OnlineGaussianMixture;

void test_soft_assignments() {
  MatrixXd x(4, 2);
  x << -2, 0, -1, 1, 1, -1, 2, 0;
  MatrixXd q(4, 2);
  q << 1, 0, .75, .25, .5, .5, 0, 1;
  std::vector<MatrixXd> c(4, MatrixXd::Identity(2, 2));
  c[2].setZero();
  c[3] << 1, 1, 1, 1;
  auto online = OnlineGaussianMixture::create(2, 2).value();
  assert(!online.model());
  assert(online.update(x.topRows(2), q.topRows(2), std::span(c).first(2)));
  assert(online.update(x.bottomRows(2), q.bottomRows(2), std::span(c).last(2)));
  const auto model = online.model();
  assert(model);
  for (int k = 0; k < 2; ++k) {
    const double count = q.col(k).sum();
    const VectorXd mean = x.transpose() * q.col(k) / count;
    MatrixXd cov = MatrixXd::Zero(2, 2);
    for (int i = 0; i < 4; ++i) {
      const VectorXd delta = x.row(i).transpose() - mean;
      cov += q(i, k) * (c[i] + delta * delta.transpose()) / count;
    }
    assert(online.statistics()[k].mass == count);
    assert(model->weights()(k) == count / 4);
    assert(model->means().row(k).transpose().isApprox(mean));
    assert(model->covariances()[k].isApprox(cov));
  }
}

void test_posterior_uncertainty() {
  auto online = OnlineGaussianMixture::create(1, 2).value();
  MatrixXd x(4, 1);
  x << -1, 1, -2, 2;
  MatrixXd q(4, 2);
  q << 1, 0, 1, 0, 0, 1, 0, 1;
  assert(!online.update_posterior(x));
  assert(online.update(x, q));
  auto points = online;
  const MatrixXd origin = MatrixXd::Zero(1, 1);
  assert(points.update_posterior(origin));
  assert(std::abs(points.statistics()[0].mass - (2 + 2.0 / 3.0)) < 1e-12);
  const std::vector<MatrixXd> c{MatrixXd::Constant(1, 1, 4)};
  assert(online.update_posterior(origin, c));
  // Uncertain log scores lose 4/2 for component zero and 4/8 for one.
  const double p = 1.0 / (1.0 + 0.5 * std::exp(1.5));
  assert(std::abs(online.statistics()[0].mass - (2 + p)) < 1e-12);
  assert(std::abs(online.statistics()[0].scatter(0, 0) - (2 + 4 * p)) < 1e-12);
}

void test_window_and_rollback() {
  auto online =
      OnlineGaussianMixture::create(1, 1, {.forgetting = 0.5, .window_batches = 2}).value();
  const MatrixXd q = MatrixXd::Ones(1, 1);
  assert(online.update(MatrixXd::Constant(1, 1, 20), q));
  assert(online.update(MatrixXd::Constant(1, 1, 2), q));
  const auto before = online.statistics().front();
  assert(std::abs(before.mean(0) - 8) < 1e-12);
  assert(!online.update(q, q * 2));
  assert(!online.update(q, q, std::vector<MatrixXd>{-q}));
  assert(!online.update(MatrixXd::Constant(1, 1, 1e200), q));
  assert(online.statistics().front().mass == before.mass);
  assert(online.statistics().front().mean == before.mean);
  assert(online.statistics().front().scatter == before.scatter);
  assert(online.update(MatrixXd::Constant(1, 1, 5), q));
  const auto model = online.model().value();
  assert(online.statistics().front().mass == 1.5);
  assert(std::abs(model.means()(0, 0) - 4.0) < 1e-12);
  assert(std::abs(model.covariances()[0](0, 0) - 2.0) < 1e-12);
}

void test_stable_ids() {
  auto online =
      OnlineGaussianMixture::create(1, 2, {.window_batches = 2, .covariance_ridge = 0.125})
          .value();
  const MatrixXd x = MatrixXd::Constant(1, 1, 4);
  assert(online.update(x, Eigen::RowVector2d(0, 1)));
  assert(online.birth().value() == 2);
  assert(online.retire(0));
  assert(!online.model());
  assert(!online.retire(0));
  assert(online.update(x, Eigen::RowVector2d(0, 1)));
  assert(online.model());
  assert(online.update(x, Eigen::RowVector2d(0, 1)));
  assert(!online.model());
  assert(online.statistics()[0].id == 1 && online.statistics()[0].mass == 0);
  assert(online.statistics()[1].id == 2 && online.statistics()[1].mass == 2);
  assert(online.retire(1));
  assert(!online.retire(2));
  assert(online.model()->covariances()[0](0, 0) == 0.125);
  assert(online.statistics()[0].scatter.isZero());
  assert(online.birth().value() == 3);
}

void test_validation() {
  assert(!OnlineGaussianMixture::create(0, 2));
  assert(!OnlineGaussianMixture::create(1, 0));
  assert(!OnlineGaussianMixture::create(1, 1, {.forgetting = 0.0}));
  assert(!OnlineGaussianMixture::create(1, 1, {.forgetting = 1.1}));
  assert(!OnlineGaussianMixture::create(1, 1, {.covariance_ridge = -1.0}));
  std::vector<MatrixXd> c{MatrixXd::Identity(2, 2)};
  assert(!vctk::validate_covariances(2, 2, c));
  assert(!vctk::validate_covariances(1, 1, c));
  c[0](0, 1) = 1e-16;
  assert(!vctk::validate_covariances(1, 2, c));
  c[0] << 0, 1, 1, 0;
  assert(!vctk::validate_covariances(1, 2, c));
  c[0](0, 0) = std::numeric_limits<double>::infinity();
  assert(!vctk::validate_covariances(1, 2, c));
}

} // namespace

int main() {
  test_soft_assignments();
  test_posterior_uncertainty();
  test_window_and_rollback();
  test_stable_ids();
  test_validation();
}
