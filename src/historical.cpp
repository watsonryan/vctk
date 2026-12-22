/**
 * @file historical.cpp
 * @brief Reproduce the evaluation order of the original Gaussian VDP kernels.
 * @author Watson
 */
#include "inference/historical.hpp"
#include <Eigen/Cholesky>
#include <limits>
#include <numbers>
#include <probutils.hpp>
#include <stdexcept>

namespace vctk::detail {
using namespace Eigen;
namespace {
VectorXd quadratic(Ref<const MatrixXd> x, Ref<const RowVectorXd> mean,
                   const MatrixXd &scale) {
  const LDLT<MatrixXd> factor(scale);
  const MatrixXd centered = (x.rowwise() - mean).transpose();
  return (centered.array() * factor.solve(centered).array())
      .colwise()
      .sum()
      .transpose();
}

double historical_logdet(const MatrixXd &scale) {
  if (!scale.allFinite())
    throw std::runtime_error("Nonfinite historical inverse scale");
  const LDLT<MatrixXd> factor(scale);
  // A contiguous vector preserves the archived Eigen packet log reduction.
  const VectorXd diagonal = factor.vectorD();
  if (factor.info() != Success || !diagonal.allFinite() ||
      (diagonal.array() <= 0.).any())
    throw std::runtime_error("Invalid historical inverse scale");
  return diagonal.array().log().sum();
}
VectorXd shapes(double nu, Index d) {
  return ((nu + 1. - ArrayXd::LinSpaced(d, 1., d)) / 2.).matrix();
}
} // namespace

HistoricalGaussian::HistoricalGaussian(double width, Index d)
    : prior_(static_cast<double>(d) * width * MatrixXd::Identity(d, d)) {}

void HistoricalGaussian::clearobs() {
  count_ = 0.;
  mean_.setZero(prior_.rows());
  scale_.setZero(prior_.rows(), prior_.rows());
}

void HistoricalGaussian::addobs(Ref<const VectorXd> q, Ref<const MatrixXd> x) {
  const MatrixXd weighted = x.array().colwise() * q.array();
  count_ += q.sum();
  mean_ += q.transpose() * x;
  scale_.noalias() += weighted.transpose() * x;
}

void HistoricalGaussian::update() {
  // Until this point mean_ and scale_ hold the first and second raw sums.
  RowVectorXd center = RowVectorXd::Zero(mean_.size());
  if (count_ > 0.)
    center = mean_ / count_;
  const MatrixXd scatter = scale_ - center.transpose() * mean_;
  constexpr double beta0 = distributions::BETAPRIOR;
  nu_ = mean_.size() + count_;
  beta_ = beta0 + count_;
  mean_ /= beta_;
  scale_ =
      prior_ + scatter + (beta0 * count_ / beta_) * center.transpose() * center;
  log_det_ = -historical_logdet(scale_);
  psi_ = probutils::mxdigamma(shapes(nu_, mean_.size())).sum();
}

VectorXd HistoricalGaussian::Eloglike(Ref<const MatrixXd> x) const {
  const double offset =
      .5 * (psi_ + log_det_ -
            mean_.size() * (1. / beta_ + std::log(std::numbers::pi)));
  return offset - .5 * nu_ * quadratic(x, mean_, scale_).array();
}

distributions::ArrayXb
HistoricalGaussian::splitobs(Ref<const MatrixXd> x) const {
  // The seed and even its orientation affect component order in archived fits.
  constexpr int iterations = 100;
  constexpr double tolerance = 1.e-8;
  VectorXd direction = VectorXd::Ones(x.cols());
  if (x.cols() > 1) {
    direction = VectorXd::LinSpaced(x.cols(), -1., 1.).normalized();
    VectorXd product(x.cols());
    for (int i = 0; i < iterations; ++i) {
      product.noalias() = scale_ * direction;
      const double norm = product.norm();
      if (norm <= std::numeric_limits<double>::epsilon())
        break;
      const VectorXd previous = direction;
      direction = product / norm;
      if ((previous - direction).norm() <= tolerance)
        break;
    }
  }
  return ((x.rowwise() - mean_) * direction).array() >= 0.;
}

double HistoricalGaussian::fenergy() const {
  const Index d = mean_.size();
  constexpr double beta0 = distributions::BETAPRIOR;
  const double trace = scale_.ldlt().solve(prior_).trace();
  const double distance = quadratic(mean_, RowVectorXd::Zero(d), scale_)(0);
  return probutils::mxlgamma(shapes(d, d)).sum() +
         (d * (beta0 / beta_ - 1. - nu_ - std::log(beta0 / beta_)) +
          nu_ * (trace + beta0 * distance) +
          d * (-historical_logdet(prior_) - log_det_) + count_ * psi_) *
             .5 -
         probutils::mxlgamma(shapes(nu_, d)).sum();
}
} // namespace vctk::detail
