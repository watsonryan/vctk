/**
 * @file probutils.cpp
 * @brief Statistical reductions, special functions and symmetric matrix
 * operations.
 * @author Watson
 */
#include "probutils.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include <Eigen/Dense>

namespace probutils {

namespace {

/* Element‑wise digamma implementation
 * Valid for positive real x.
 */
[[nodiscard]] double digamma_impl(double x) noexcept {
  if (!std::isfinite(x) || x <= 0.0) return std::numeric_limits<double>::quiet_NaN();
  double result = 0.0;
  while (x < 16.0) {
    result -= 1.0 / x;
    x += 1.0;
  }
  const double inv = 1.0 / x;
  const double inv2 = inv * inv;
  // Bernoulli expansion through x^-12. For x>=16 the first omitted term
  // has magnitude <= (1/12)*16^-14 < 1.2e-18, below double roundoff.
  result += std::log(x) - 0.5 * inv - inv2 *
      (1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 *
      (1.0 / 240.0 - inv2 * (1.0 / 132.0 - inv2 * (691.0 / 32760.0))))));
  return result;
}

inline void throw_if(bool cond, const char *msg) {
  if (cond)
    throw std::invalid_argument(msg);
}

[[nodiscard]] inline Eigen::RowVectorXd
row_mean(Eigen::Ref<const Eigen::MatrixXd> X) {
  return X.colwise().mean();
}

} // namespace

// ─────────────────────────────────────────────────────────────────────────────
//  Descriptive statistics
// ─────────────────────────────────────────────────────────────────────────────
Eigen::RowVectorXd mean(Eigen::Ref<const Eigen::MatrixXd> X) {
  throw_if(X.rows() == 0, "mean: empty matrix");
  return row_mean(X);
}

Eigen::RowVectorXd mean(const std::vector<Eigen::MatrixXd> &X) {
  throw_if(X.empty(), "mean: vector is empty");

  const Index D = X.front().cols();
  Eigen::RowVectorXd sum = Eigen::RowVectorXd::Zero(D);
  Index Ntotal = 0;

  for (const auto &m : X) {
    throw_if(m.cols() != D, "mean: inconsistent dimensions in vector");
    sum += m.colwise().sum();
    Ntotal += m.rows();
  }
  throw_if(Ntotal == 0, "mean: total observation count is zero");
  return sum / static_cast<double>(Ntotal);
}

Eigen::RowVectorXd stdev(Eigen::Ref<const Eigen::MatrixXd> X) {
  throw_if(X.rows() < 2, "stdev: need at least two observations");
  const auto mu = row_mean(X);
  return ((X.rowwise() - mu).array().square().colwise().sum() /
          static_cast<double>(X.rows() - 1))
      .sqrt();
}

Eigen::MatrixXd cov(Eigen::Ref<const Eigen::MatrixXd> X) {
  throw_if(X.rows() < 2, "cov: need at least two observations");
  const auto mu = row_mean(X);
  Eigen::MatrixXd centred = X.rowwise() - mu;
  return (centred.adjoint() * centred) / static_cast<double>(X.rows() - 1);
}

Eigen::MatrixXd cov(const std::vector<Eigen::MatrixXd> &Xv) {
  throw_if(Xv.empty(), "cov: vector is empty");

  const Index D = Xv.front().cols();
  Index Ntotal = 0;
  Eigen::RowVectorXd mu = Eigen::RowVectorXd::Zero(D);

  // 1st pass — global mean
  for (const auto &X : Xv) {
    throw_if(X.cols() != D, "cov: inconsistent dimensions in vector");
    mu += X.colwise().sum();
    Ntotal += X.rows();
  }
  throw_if(Ntotal < 2, "cov: need at least two total observations");
  mu /= static_cast<double>(Ntotal);

  // 2nd pass — covariance accumulation
  Eigen::MatrixXd S = Eigen::MatrixXd::Zero(D, D);
  for (const auto &X : Xv) {
    Eigen::MatrixXd centred = X.rowwise() - mu;
    S.noalias() += centred.adjoint() * centred;
  }
  return S / static_cast<double>(Ntotal - 1);
}

// ─────────────────────────────────────────────────────────────────────────────
//  Distance & likelihood helpers
// ─────────────────────────────────────────────────────────────────────────────
Eigen::VectorXd mahaldist(Eigen::Ref<const Eigen::MatrixXd> X,
                          Eigen::Ref<const Eigen::RowVectorXd> mu,
                          Eigen::Ref<const Eigen::MatrixXd> A) {
  throw_if(X.cols() != mu.cols() || X.cols() != A.cols(),
           "mahaldist: incompatible dimensionality");
  throw_if(A.rows() != A.cols(), "mahaldist: A must be square");

  const Eigen::LLT<Eigen::MatrixXd> factor(A);
  throw_if(factor.info() != Eigen::Success || !A.allFinite(),
           "mahaldist: A is not positive definite");
  return mahaldist_from_cholesky(X, mu, factor.matrixLLT());
}

Eigen::VectorXd
mahaldist_from_cholesky(Eigen::Ref<const Eigen::MatrixXd> X,
                        Eigen::Ref<const Eigen::RowVectorXd> mu,
                        Eigen::Ref<const Eigen::MatrixXd> lower) {
  throw_if(X.cols() != mu.size() || X.cols() != lower.rows() ||
               lower.rows() != lower.cols(),
           "mahaldist_from_cholesky: dimension mismatch");
  constexpr Index tile_rows = 512;
  Eigen::VectorXd result(X.rows());
  Eigen::MatrixXd tile(X.cols(), std::min(tile_rows, X.rows()));
  for (Index i = 0; i < X.rows(); i += tile_rows) {
    const Index count = std::min(tile_rows, X.rows() - i);
    auto white = tile.leftCols(count);
    white = (X.middleRows(i, count).rowwise() - mu).transpose();
    lower.triangularView<Eigen::Lower>().solveInPlace(white);
    result.segment(i, count) = white.colwise().squaredNorm().transpose();
  }
  return result;
}

Eigen::VectorXd logsumexp(Eigen::Ref<const Eigen::MatrixXd> X) {
  throw_if(X.cols() == 0, "logsumexp: empty row");
  const Eigen::VectorXd mx = X.rowwise().maxCoeff();
  const Eigen::ArrayXd se = (X.colwise() - mx).array().exp().rowwise().sum();
  return mx + se.log().matrix();
}

// ─────────────────────────────────────────────────────────────────────────────
//  Linear‑algebra helpers
// ─────────────────────────────────────────────────────────────────────────────
double eigpower(Eigen::Ref<const Eigen::MatrixXd> A, Eigen::VectorXd &eigvec) {
  throw_if(A.rows() == 0 || A.rows() != A.cols() || !A.allFinite(),
           "eigpower: expected a finite nonempty square matrix");
  // Single-seed power iteration can completely miss an orthogonal leading axis.
  const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(A);
  if (solver.info() != Eigen::Success)
    throw std::runtime_error("eigpower: eigensolver did not converge");
  Index index;
  solver.eigenvalues().cwiseAbs().maxCoeff(&index);
  eigvec = solver.eigenvectors().col(index);
  // Orient as the historical power iteration did, but retain the true
  // leading axis even when its projection onto that seed vanishes.
  double orientation =
      eigvec.dot(Eigen::VectorXd::LinSpaced(A.rows(), -1., 1.));
  if (orientation == 0.) {
    Index pivot;
    eigvec.cwiseAbs().maxCoeff(&pivot);
    orientation = eigvec(pivot);
  }
  if (orientation < 0.)
    eigvec = -eigvec;
  return solver.eigenvalues()(index);
}

double logdet(Eigen::Ref<const Eigen::MatrixXd> A) {
  throw_if(A.rows() != A.cols(), "logdet: A must be square");

  const Eigen::LDLT<Eigen::MatrixXd> factor(A);
  const auto d = factor.vectorD();
  throw_if(factor.info() != Eigen::Success || !d.allFinite() ||
               (d.array() <= 0).any(),
           "logdet: A is not positive definite");

  return d.array().log().sum();
}

// ─────────────────────────────────────────────────────────────────────────────
//  Special‑function helpers
// ─────────────────────────────────────────────────────────────────────────────
Eigen::MatrixXd mxdigamma(Eigen::Ref<const Eigen::MatrixXd> X) {
  return X.unaryExpr([](double v) { return digamma_impl(v); });
}

Eigen::MatrixXd mxlgamma(Eigen::Ref<const Eigen::MatrixXd> X) {
  return X.unaryExpr([](double v) { return std::lgamma(v); });
}

double digamma(double x) noexcept { return digamma_impl(x); }

} // namespace probutils
