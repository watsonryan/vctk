/**
 * @file test_model.cpp
 * @brief Analytical tests for Gaussian densities, conditioning and persistence.
 * @author Watson
 */
#include <vctk/mixture/model.hpp>

#include <array>
#include <barrier>
#include <cassert>
#include <cmath>
#include <limits>
#include <numbers>
#include <sstream>
#include <thread>
#include <vector>

namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using vctk::GaussianMixture;

void test_batch_inference() {
  // At zero the narrower, lower-mass component wins by density.
  auto model =
      GaussianMixture::create(Eigen::Vector3d(3, 2, 0), MatrixXd::Zero(3, 1),
                              {MatrixXd::Constant(1, 1, 9),
                               MatrixXd::Ones(1, 1), MatrixXd::Ones(1, 1)});
  assert(model);
  MatrixXd x = MatrixXd::Zero(513, 1);
  x(512, 0) = 1000;
  const auto p = model->responsibilities(x);
  const auto labels = model->predict(x);
  const auto density = model->log_density(x);
  assert(p && labels && density);
  assert(p->rows() == 513 && p->cols() == 3);
  assert(p->rowwise().sum().isApprox(VectorXd::Ones(513)));
  assert(p->col(2).isZero());
  assert(std::abs((*p)(0, 1) - 2.0 / 3.0) < 1e-14);
  assert((*labels)(0) == 1 && (*labels)(512) == 0);
  assert((*p)(512, 0) == 1.0);
  assert(density->allFinite());
  assert(std::abs((*density)(0) -
                  std::log(0.6 / std::sqrt(2 * std::numbers::pi))) < 1e-14);
  assert(std::abs(model->score(x).value() - density->mean()) < 1e-11);
  assert(!model->score(MatrixXd(0, 1)));
  assert(!model->responsibilities(MatrixXd::Zero(1, 2)));
  assert(!model->predict(
      MatrixXd::Constant(1, 1, std::numeric_limits<double>::infinity())));
  assert(!model->log_density(
      MatrixXd::Constant(1, 1, std::numeric_limits<double>::max())));
}

void test_moments_and_ties() {
  const auto model =
      GaussianMixture::create(Eigen::Vector2d::Ones(), Eigen::Vector2d(-1, 1),
                              {MatrixXd::Ones(1, 1), MatrixXd::Ones(1, 1)});
  assert(model);
  assert(model->moments().mean.isZero());
  assert(std::abs(model->moments().covariance(0, 0) - 2.0) < 1e-14);
  assert(model->predict(MatrixXd::Zero(1, 1)).value()(0) == 0);
}

void test_conditioning() {
  Eigen::Matrix2d covariance;
  covariance << 4, 2, 2, 5;
  Eigen::Matrix2d means;
  means << 1, 2, 5, 4;
  auto model = GaussianMixture::create(Eigen::Vector2d::Ones(), means,
                                       {covariance, covariance});
  assert(model);
  const auto given =
      model->conditional(std::array<Index, 1>{0}, VectorXd::Ones(1));
  assert(given && given->dimension() == 1 && given->size() == 2);
  assert(given->means().isApprox(VectorXd::Constant(2, 2)));
  assert(std::abs(given->weights()(0) - 1.0 / (1.0 + std::exp(-2.0))) < 1e-14);
  assert(std::abs(given->moments().covariance(0, 0) - 4.0) < 1e-14);

  MatrixXd cov = MatrixXd::Identity(4, 4);
  cov(0, 3) = cov(3, 0) = 0.25;
  cov(1, 2) = cov(2, 1) = 0.5;
  auto multi =
      GaussianMixture::create(VectorXd::Ones(1), MatrixXd::Zero(1, 4), {cov});
  assert(multi);
  const Eigen::Vector2d values(4, -1);
  auto result = multi->conditional(std::array<Index, 2>{3, 1}, values);
  assert(result && result->moments().mean.isApprox(Eigen::Vector2d(1, -0.5)));
  assert(multi->conditional({}, VectorXd()).value().dimension() == 4);
  assert(!multi->conditional(std::array<Index, 2>{1, 1}, values));
  assert(!multi->conditional(std::array<Index, 2>{-1, 1}, values));
  assert(!multi->conditional(std::array<Index, 2>{1, 4}, values));
  assert(!multi->conditional(std::array<Index, 1>{1}, values));
  assert(!model->conditional(std::array<Index, 2>{0, 1}, values));
}

void test_invalid_parameters() {
  const auto one = VectorXd::Ones(1);
  const auto mean = MatrixXd::Zero(1, 2);
  const auto identity = MatrixXd::Identity(2, 2);
  assert(!GaussianMixture::create(VectorXd::Zero(1), mean, {identity}));
  assert(!GaussianMixture::create(-one, mean, {identity}));
  assert(!GaussianMixture::create(one, mean, {}));
  assert(!GaussianMixture::create(one, mean, {MatrixXd::Zero(2, 2)}));
  MatrixXd asymmetric = identity;
  asymmetric(0, 1) = 1;
  assert(!GaussianMixture::create(one, mean, {asymmetric}));
}

void test_persistence() {
  Eigen::Matrix2d cov;
  cov << 0.2, -0.1, -0.1, 0.4;
  const auto model = GaussianMixture::create(
      Eigen::Vector2d(0.7, 0.3), Eigen::Matrix2d::Identity(), {cov, 3 * cov});
  assert(model);
  std::stringstream text;
  assert(model->save(text));
  const auto copy = GaussianMixture::load(text);
  assert(copy && copy->weights().isApprox(model->weights()));
  assert(copy->means() == model->means());
  assert(copy->covariances() == model->covariances());
  assert(copy->log_density(cov)->isApprox(model->log_density(cov).value()));
  for (const auto *data :
       {"VCTK_GMM 2 1 1 1 0 1", "VCTK_GMM 1 1 1 1 0",
        "VCTK_GMM 1 1 1 1 0 1 trailing", "VCTK_GMM 1 1 1 1 0 -1",
        "VCTK_GMM 1 1 9223372036854775807", "VCTK_GMM 1 1 100000"}) {
    std::istringstream bad(data);
    assert(!GaussianMixture::load(bad));
  }
  text.setstate(std::ios::badbit);
  assert(!model->save(text));
}

/// @brief Compare all diagonal queries with the same density in full form.
void test_diagonal_queries() {
  const Eigen::Vector3d weights(3, 1, 0);
  MatrixXd means(3, 4), variances(3, 4);
  means << 1, -1, .5, 0, -1, 3, 0, 2, 0, 0, 0, 0;
  variances << 1, 4, .5, 2, 3, 1, 2, 5, .1, .1, .1, .1;
  std::vector<MatrixXd> cov;
  for (Index i = 0; i < variances.rows(); ++i)
    cov.emplace_back(variances.row(i).asDiagonal());
  const auto full = GaussianMixture::create(weights, means, cov).value();
  const auto diag =
      GaussianMixture::create_diagonal(weights, means, variances).value();
  assert(!full.is_diagonal() && full.diagonal_variances().size() == 0);
  assert(diag.is_diagonal() && diag.diagonal_variances() == variances);

  // Race both first reads. Distinct component means induce a nonzero
  // off-diagonal entry even though every component is diagonal.
  std::barrier<> gate(2);
  auto inspect = [&] {
    gate.arrive_and_wait();
    const auto &moments = diag.moments();
    assert(moments.mean.isApprox(full.mean()));
    assert(moments.covariance.isApprox(full.moments().covariance));
    assert(std::abs(moments.covariance(0, 1) + 1.5) < 1e-12);
    gate.arrive_and_wait();
    assert(diag.covariances() == cov);
  };
  std::thread reader(inspect);
  inspect();
  reader.join();

  const auto p = diag.responsibilities(means).value();
  assert(p.col(2).isZero() && p.isApprox(full.responsibilities(means).value()));
  assert(diag.predict(means).value() == full.predict(means).value());
  assert(diag.log_density(means).value().isApprox(
      full.log_density(means).value()));
  assert(std::abs(diag.score(means).value() - full.score(means).value()) <
         1e-12);
  // Off-diagonal input uncertainty drops out of trace(diagonal precision × C).
  const std::vector<MatrixXd> noise(3, MatrixXd::Ones(4, 4));
  const auto q = diag.expected_responsibilities(means, noise).value();
  assert(!q.isApprox(p));
  assert(q.isApprox(full.expected_responsibilities(means, noise).value()));

  const std::array<Index, 2> observed{3, 1};
  const Eigen::Vector2d values(-1, 2);
  const auto given = diag.conditional(observed, values).value();
  const auto reference = full.conditional(observed, values).value();
  assert(given.is_diagonal() && given.dimension() == 2);
  assert(given.means() == reference.means());
  assert(given.weights().isApprox(reference.weights()));
  assert(given.diagonal_variances().col(0) == variances.col(0));
  assert(given.diagonal_variances().col(1) == variances.col(2));
  assert(!diag.conditional(std::array<Index, 2>{1, 1}, values));
}

/// @brief Pin the compact wire format and reject invalid diagonal parameters.
void test_diagonal_persistence() {
  std::istringstream input("VCTK_DGMM 1 1 2 1 3 -4 .25 9");
  const auto model = GaussianMixture::load(input).value();
  assert(model.is_diagonal() && model.mean() == Eigen::Vector2d(3, -4));
  assert(model.diagonal_variances() == Eigen::RowVector2d(.25, 9));
  std::stringstream text;
  assert(model.save(text));
  assert(text.str().starts_with("VCTK_DGMM 1 1 2"));
  const auto copy = GaussianMixture::load(text).value();
  assert(copy.is_diagonal() && copy.weights() == model.weights());
  assert(copy.means() == model.means());
  assert(copy.diagonal_variances() == model.diagonal_variances());
  for (const auto *data :
       {"VCTK_DGMM 2 1 1 1 0 1", "VCTK_DGMM 1 1 2 1 0 1 2",
        "VCTK_DGMM 1 1 1 1 0 0", "VCTK_DGMM 1 1 1 1 0 1 extra",
        "VCTK_DGMM 1 1 9223372036854775807"}) {
    std::istringstream bad(data);
    assert(!GaussianMixture::load(bad));
  }
  const auto w = VectorXd::Ones(1);
  const auto mu = MatrixXd::Zero(1, 2);
  assert(!GaussianMixture::create_diagonal(w, mu, MatrixXd::Ones(2, 1)));
  assert(!GaussianMixture::create_diagonal(w, mu, Eigen::RowVector2d(1, -1)));
  assert(!GaussianMixture::create_diagonal(
      w, mu, Eigen::RowVector2d(1, std::numeric_limits<double>::infinity())));
  assert(!GaussianMixture::create_diagonal(-w, mu, MatrixXd::Ones(1, 2)));
}

} // namespace

int main() {
  test_batch_inference();
  test_moments_and_ties();
  test_conditioning();
  test_invalid_parameters();
  test_persistence();
  test_diagonal_queries();
  test_diagonal_persistence();
}
