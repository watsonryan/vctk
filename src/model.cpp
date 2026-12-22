/**
 * @file model.cpp
 * @brief Gaussian scoring, conditioning and versioned model I/O.
 * @author Watson
 */
#include <vctk/mixture/model.hpp>
#include <vctk/statistics/validation.hpp>

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <istream>
#include <limits>
#include <locale>
#include <mutex>
#include <numbers>
#include <numeric>
#include <ostream>
#include <string>
#include <utility>

namespace vctk {
namespace {

using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;
using Eigen::VectorXi;

std::unexpected<Error> invalid(const char *reason) {
  return std::unexpected(Error{ErrorCode::InvalidArgument, reason});
}

std::unexpected<Error> numerical(const char *reason) {
  return std::unexpected(Error{ErrorCode::NumericalFailure, reason});
}

std::unexpected<Error> io_failure(const char *reason) {
  return std::unexpected(Error{ErrorCode::IoFailure, reason});
}

// The product of the Cholesky diagonal is the square root of det(cov).
double log_coefficient(double weight, Eigen::Ref<const MatrixXd> lower) {
  if (weight == 0.0)
    return -std::numeric_limits<double>::infinity();
  return std::log(weight) - lower.diagonal().array().log().sum() -
         0.5 * lower.rows() * std::log(2.0 * std::numbers::pi);
}

// Callers guarantee at least one finite log score and no NaNs.
void normalize(Eigen::Ref<VectorXd> scores, double maximum) {
  scores.array() = (scores.array() - maximum).exp();
  scores /= scores.sum();
}

double log_sum_exp(Eigen::Ref<const VectorXd> scores, double maximum) {
  return maximum + std::log((scores.array() - maximum).exp().sum());
}

/// @brief Validate common parameters and normalize masses without overflowing.
Result<void> normalize_weights(VectorXd &weights, const MatrixXd &means) {
  const Index k = weights.size();
  if (k < 1 || k > std::numeric_limits<int>::max() || means.cols() < 1 || means.rows() != k)
    return invalid("Expected K weights and a K by D matrix of means");
  if (!means.allFinite() || !weights.allFinite() || (weights.array() < 0).any() ||
      weights.maxCoeff() <= 0)
    return invalid("Expected finite means and nonnegative weights with positive mass");
  if (weights.maxCoeff() >= std::numeric_limits<double>::max() / k)
    weights /= weights.maxCoeff();
  weights /= weights.sum();
  return {};
}
} // namespace

/// @brief Compact parameters with two independent, thread-safe dense views.
/// Copies of a model share this immutable data and its optional caches.
struct GaussianMixture::Diagonal {
  MatrixXd variances;
  MatrixXd inverse_stddev;
  GaussianMoments moments;
  std::vector<MatrixXd> covariances;
  std::once_flag expand_components;
  std::once_flag expand_moments;
};

Result<GaussianMixture> GaussianMixture::create(VectorXd weights, MatrixXd means,
                                                std::vector<MatrixXd> covariances) {
  if (auto valid = normalize_weights(weights, means); !valid)
    return std::unexpected(valid.error());
  const Index k = weights.size();
  const Index d = means.cols();
  if (covariances.size() != static_cast<std::size_t>(k))
    return invalid("Expected K covariance matrices");
  GaussianMixture model;
  model.log_coefficients_.resize(k);
  model.factors_.reserve(covariances.size());
  auto &moments = model.moments_;
  moments.mean = means.transpose() * weights;
  moments.covariance = MatrixXd::Zero(d, d);
  for (Index i = 0; i < k; ++i) {
    auto &cov = covariances[i];
    if (cov.rows() != d || cov.cols() != d || !cov.allFinite())
      return invalid("Expected finite D by D component covariances");
    if ((cov - cov.transpose()).cwiseAbs().maxCoeff() > 1e-12 * cov.cwiseAbs().maxCoeff())
      return invalid("Component covariance must be symmetric");
    for (Index j = 0; j < d; ++j)
      for (Index l = 0; l < j; ++l)
        cov(j, l) = cov(l, j) = std::midpoint(cov(j, l), cov(l, j));

    const Eigen::LLT<MatrixXd> factor(cov);
    if (factor.info() != Eigen::Success)
      return invalid("Component covariance must be positive definite");
    model.factors_.emplace_back(factor.matrixL());
    if (!model.factors_.back().allFinite())
      return numerical("Nonfinite Cholesky factor");
    model.log_coefficients_(i) = log_coefficient(weights(i), model.factors_.back());

    // The centered form avoids subtracting two large raw second moments.
    if (weights(i) > 0.0) {
      const VectorXd delta = std::sqrt(weights(i)) * (means.row(i).transpose() - moments.mean);
      moments.covariance.noalias() += weights(i) * cov + delta * delta.transpose();
    }
  }
  if (!moments.mean.allFinite() || !moments.covariance.allFinite())
    return numerical("Mixture moments exceed the representable range");

  model.means_ = std::move(means);
  model.weights_ = std::move(weights);
  model.covariances_ = std::move(covariances);
  return model;
}

Result<GaussianMixture> GaussianMixture::create_diagonal(VectorXd weights, MatrixXd means,
                                                         MatrixXd variances) {
  if (auto valid = normalize_weights(weights, means); !valid)
    return std::unexpected(valid.error());
  if (variances.rows() != means.rows() || variances.cols() != means.cols() ||
      !variances.allFinite() || (variances.array() <= 0.).any())
    return invalid("Expected a K by D matrix of finite positive variances");

  GaussianMixture model;
  model.diagonal_ = std::make_shared<Diagonal>();
  auto &diag = *model.diagonal_;
  diag.moments.mean = means.transpose() * weights;
  // The diagonal bounds every entry of a covariance by Cauchy-Schwarz.
  // Check it in linear space before deferring the dense outer products.
  VectorXd marginal = variances.transpose() * weights;
  model.log_coefficients_.resize(weights.size());
  const double normalizer = means.cols() * std::log(2.0 * std::numbers::pi);
  for (Index i = 0; i < weights.size(); ++i) {
    if (weights(i) == 0.) {
      model.log_coefficients_(i) = -std::numeric_limits<double>::infinity();
      continue;
    }
    const auto delta = means.row(i).transpose() - diag.moments.mean;
    marginal.array() += (std::sqrt(weights(i)) * delta.array()).square();
    model.log_coefficients_(i) =
        std::log(weights(i)) - .5 * (normalizer + variances.row(i).array().log().sum());
  }
  if (!diag.moments.mean.allFinite() || !marginal.allFinite())
    return numerical("Mixture moments exceed the representable range");
  // Inverting after the square root keeps even subnormal variances usable.
  diag.inverse_stddev = variances.array().sqrt().inverse();
  diag.variances = std::move(variances);
  model.means_ = std::move(means);
  model.weights_ = std::move(weights);
  return model;
}

const MatrixXd &GaussianMixture::diagonal_variances() const noexcept {
  static const MatrixXd empty;
  return diagonal_ ? diagonal_->variances : empty;
}

const std::vector<MatrixXd> &GaussianMixture::covariances() const {
  if (!diagonal_)
    return covariances_;
  std::call_once(diagonal_->expand_components, [this] {
    std::vector<MatrixXd> expanded;
    expanded.reserve(size());
    for (Index i = 0; i < size(); ++i)
      expanded.emplace_back(diagonal_->variances.row(i).asDiagonal());
    diagonal_->covariances = std::move(expanded);
  });
  return diagonal_->covariances;
}

const VectorXd &GaussianMixture::mean() const noexcept {
  return diagonal_ ? diagonal_->moments.mean : moments_.mean;
}

const GaussianMoments &GaussianMixture::moments() const {
  if (!diagonal_)
    return moments_;
  std::call_once(diagonal_->expand_moments, [this] {
    MatrixXd cov = (diagonal_->variances.transpose() * weights_).asDiagonal();
    // Distinct component means can induce correlation even in a diagonal model.
    for (Index i = 0; i < size(); ++i) {
      if (weights_(i) == 0.)
        continue;
      const VectorXd delta = std::sqrt(weights_(i)) * (means_.row(i).transpose() - mean());
      cov.noalias() += delta * delta.transpose();
    }
    diagonal_->moments.covariance = std::move(cov);
  });
  return diagonal_->moments;
}

template <typename Consumer>
Result<void> GaussianMixture::for_each_row(Eigen::Ref<const MatrixXd> observations,
                                           Consumer consume,
                                           std::span<const MatrixXd> covariances) const {
  if (observations.cols() != dimension() || !observations.allFinite())
    return invalid("Expected finite observations with the model's feature count");

  // The trace correction costs O(D²) per row after forming each precision.
  std::vector<MatrixXd> precision;
  if (!diagonal_ && !covariances.empty()) {
    const MatrixXd identity = MatrixXd::Identity(dimension(), dimension());
    precision.reserve(factors_.size());
    for (const auto &factor : factors_) {
      const MatrixXd whitening = factor.triangularView<Eigen::Lower>().solve(identity);
      precision.emplace_back(whitening.transpose() * whitening);
    }
  }

  // Bound temporary storage independently of batch length. A column holds
  // one observation so that normalization scans contiguous component scores.
  const Index block = std::min<Index>(observations.rows(), 256);
  MatrixXd scratch(diagonal_ ? 1 : dimension(), block);
  MatrixXd scores(size(), block);
  for (Index start = 0; start < observations.rows(); start += block) {
    const Index count = std::min(block, observations.rows() - start);
    auto whitened = scratch.leftCols(count);
    for (Index i = 0; i < size(); ++i) {
      auto row = scores.row(i).head(count);
      if (weights_(i) == 0.0) {
        row.setConstant(-std::numeric_limits<double>::infinity());
        continue;
      }
      if (diagonal_) {
        // Scan contiguous segments of each feature. One scalar per row
        // suffices for the running squared distance.
        auto distance = whitened.row(0);
        distance.setZero();
        for (Index j = 0; j < dimension(); ++j) {
          const auto x = observations.col(j).segment(start, count);
          distance.array() +=
              ((x.transpose().array() - means_(i, j)) * diagonal_->inverse_stddev(i, j)).square();
        }
        row.array() = log_coefficients_(i) - 0.5 * distance.array();
        if (!covariances.empty()) {
          const auto variance = diagonal_->variances.row(i).transpose();
          for (Index j = 0; j < count; ++j)
            row(j) -= 0.5 * covariances[start + j].diagonal().cwiseQuotient(variance).sum();
        }
        continue;
      }
      whitened = (observations.middleRows(start, count).rowwise() - means_.row(i)).transpose();
      factors_[i].triangularView<Eigen::Lower>().solveInPlace(whitened);
      row.array() = log_coefficients_(i) - 0.5 * whitened.colwise().squaredNorm().array();
      if (!covariances.empty()) {
        for (Index j = 0; j < count; ++j)
          row(j) -= 0.5 * precision[i].cwiseProduct(covariances[start + j]).sum();
      }
    }
    for (Index j = 0; j < count; ++j) {
      auto column = scores.col(j);
      Index best;
      const double maximum = column.maxCoeff(&best);
      if (!std::isfinite(maximum) || column.hasNaN())
        return numerical("Gaussian log scores exceed the representable range");
      consume(start + j, column, best, maximum);
    }
  }
  return {};
}

Result<VectorXi> GaussianMixture::predict(Eigen::Ref<const MatrixXd> x) const {
  VectorXi labels(x.rows());
  auto status = for_each_row(
      x, [&](Index i, auto, Index best, double) { labels(i) = static_cast<int>(best); });
  if (!status)
    return std::unexpected(status.error());
  return labels;
}

Result<MatrixXd> GaussianMixture::responsibilities(Eigen::Ref<const MatrixXd> x) const {
  return expected_responsibilities(x, {});
}

Result<MatrixXd>
GaussianMixture::expected_responsibilities(Eigen::Ref<const MatrixXd> x,
                                           std::span<const MatrixXd> covariances) const {
  if (auto valid = validate_covariances(x.rows(), dimension(), covariances); !valid)
    return std::unexpected(valid.error());
  MatrixXd probs(x.rows(), size());
  auto status = for_each_row(
      x,
      [&](Index i, auto column, Index, double maximum) {
        normalize(column, maximum);
        probs.row(i) = column.transpose();
      },
      covariances);
  if (!status)
    return std::unexpected(status.error());
  return probs;
}

Result<VectorXd> GaussianMixture::log_density(Eigen::Ref<const MatrixXd> x) const {
  VectorXd result(x.rows());
  auto status = for_each_row(x, [&](Index i, auto column, Index, double maximum) {
    result(i) = log_sum_exp(column, maximum);
  });
  if (!status)
    return std::unexpected(status.error());
  return result;
}

Result<double> GaussianMixture::score(Eigen::Ref<const MatrixXd> x) const {
  if (x.rows() == 0)
    return invalid("Scoring requires at least one observation");
  double mean = 0.0;
  auto status = for_each_row(x, [&](Index, auto column, Index, double maximum) {
    mean += log_sum_exp(column, maximum) / static_cast<double>(x.rows());
  });
  if (!status)
    return std::unexpected(status.error());
  if (!std::isfinite(mean))
    return numerical("Mean log density exceeds the representable range");
  return mean;
}

Result<GaussianMixture> GaussianMixture::conditional(std::span<const Index> observed,
                                                     Eigen::Ref<const VectorXd> values) const {
  const Index n = values.size();
  const Index d = dimension();
  if (observed.size() != static_cast<std::size_t>(n) || n >= d || !values.allFinite())
    return invalid("Expected one finite value per observed coordinate and at "
                   "least one free coordinate");
  if (n == 0)
    return *this;

  std::vector<bool> used(d, false);
  for (Index j : observed) {
    if (j < 0 || j >= d || used[j])
      return invalid("Observed coordinates must be distinct and in range");
    used[j] = true;
  }
  std::vector<Index> order(observed.begin(), observed.end());
  for (Index j = 0; j < d; ++j)
    if (!used[j])
      order.push_back(j);

  VectorXd scores(size());
  MatrixXd means(size(), d - n);
  if (diagonal_) {
    // Conditioning independent features only changes the component weights.
    MatrixXd variances(size(), d - n);
    for (Index j = n; j < d; ++j) {
      means.col(j - n) = means_.col(order[j]);
      variances.col(j - n) = diagonal_->variances.col(order[j]);
    }
    for (Index i = 0; i < size(); ++i) {
      scores(i) =
          weights_(i) == 0. ? -std::numeric_limits<double>::infinity() : std::log(weights_(i));
      for (Index j = 0; j < n; ++j) {
        const Index feature = order[j];
        const double z = (values(j) - means_(i, feature)) * diagonal_->inverse_stddev(i, feature);
        // The common Gaussian normalizer cancels when normalizing scores.
        scores(i) -= .5 * (std::log(diagonal_->variances(i, feature)) + z * z);
      }
    }
    const double maximum = scores.maxCoeff();
    if (!std::isfinite(maximum) || scores.hasNaN())
      return numerical("Conditional weights exceed the representable range");
    normalize(scores, maximum);
    return create_diagonal(std::move(scores), std::move(means), std::move(variances));
  }
  std::vector<MatrixXd> covariances;
  covariances.reserve(size());
  for (Index i = 0; i < size(); ++i) {
    // Put observed coordinates first. The trailing Cholesky block factors
    // the conditional covariance, avoiding an explicit matrix inverse.
    Eigen::LLT<MatrixXd> factor(covariances_[i](order, order));
    if (factor.info() != Eigen::Success)
      return numerical("Could not factor the reordered component covariance");
    const MatrixXd lower = factor.matrixL();
    const auto xx = lower.topLeftCorner(n, n);
    const auto yx = lower.bottomLeftCorner(d - n, n);
    const auto yy = lower.bottomRightCorner(d - n, d - n);
    const VectorXd mu = means_.row(i)(order).transpose();
    VectorXd z = values - mu.head(n);
    xx.triangularView<Eigen::Lower>().solveInPlace(z);
    scores(i) = log_coefficient(weights_(i), xx) - 0.5 * z.squaredNorm();
    means.row(i) = (mu.tail(d - n) + yx * z).transpose();
    covariances.emplace_back(yy * yy.transpose());
  }
  const double maximum = scores.maxCoeff();
  if (!std::isfinite(maximum) || scores.hasNaN() || !means.allFinite())
    return numerical("Conditional parameters exceed the representable range");
  normalize(scores, maximum);
  return create(std::move(scores), std::move(means), std::move(covariances));
}

Result<void> GaussianMixture::save(std::ostream &output) const {
  if (!output)
    return io_failure("Model output stream is unavailable");
  // Format independently of the caller's locale, precision and exception mask.
  std::ostream out(output.rdbuf());
  out.imbue(std::locale::classic());
  out << std::setprecision(std::numeric_limits<double>::max_digits10);
  out << (diagonal_ ? "VCTK_DGMM 1 " : "VCTK_GMM 1 ") << size() << ' ' << dimension() << '\n';
  for (Index i = 0; i < size(); ++i) {
    out << weights_(i);
    for (Index j = 0; j < dimension(); ++j)
      out << ' ' << means_(i, j);
    if (diagonal_) {
      for (Index j = 0; j < dimension(); ++j)
        out << ' ' << diagonal_->variances(i, j);
    } else {
      for (Index j = 0; j < dimension(); ++j)
        for (Index l = 0; l < dimension(); ++l)
          out << ' ' << covariances_[i](j, l);
    }
    out << '\n';
  }
  if (!out)
    return io_failure("Failed to write Gaussian mixture");
  return {};
}

Result<GaussianMixture> GaussianMixture::load(std::istream &input) {
  if (!input)
    return io_failure("Model input stream is unavailable");
  std::istream in(input.rdbuf());
  in.imbue(std::locale::classic());
  std::string tag;
  int version;
  Index k, d;
  if (!(in >> tag >> version >> k >> d) || (tag != "VCTK_GMM" && tag != "VCTK_DGMM") ||
      version != 1)
    return io_failure("Expected a VCTK_GMM or VCTK_DGMM version 1 header");
  const bool diagonal = tag == "VCTK_DGMM";

  // Check the record size before doing any multiplication. Allocate storage
  // only as values arrive so a truncated header cannot force a large matrix.
  constexpr Index limit = std::numeric_limits<Index>::max() / sizeof(double);
  const Index width = diagonal ? 1 : d;
  if (k <= 0 || k > std::numeric_limits<int>::max() || d <= 0 || d >= limit ||
      width > (limit - 1 - d) / d || k > limit / (1 + d + d * width))
    return io_failure("Invalid Gaussian mixture dimensions");
  const Index count = k * (1 + d + d * width);
  std::vector<double> data;
  for (Index j = 0; j < count; ++j) {
    double value;
    if (!(in >> value))
      return io_failure("Incomplete or malformed Gaussian mixture");
    data.push_back(value);
  }
  in >> std::ws;
  if (!in.eof() || in.bad())
    return io_failure("Unexpected data after Gaussian mixture");

  VectorXd weights(k);
  MatrixXd means(k, d);
  MatrixXd variances;
  std::vector<MatrixXd> covariances;
  if (diagonal)
    variances.resize(k, d);
  else
    covariances.reserve(k);
  const double *cursor = data.data();
  for (Index i = 0; i < k; ++i) {
    weights(i) = *cursor++;
    means.row(i) = Eigen::Map<const Eigen::RowVectorXd>(cursor, d);
    cursor += d;
    if (diagonal)
      variances.row(i) = Eigen::Map<const Eigen::RowVectorXd>(cursor, d);
    else
      covariances.emplace_back(Eigen::Map<const MatrixXd>(cursor, d, d).transpose());
    cursor += d * width;
  }
  if (diagonal)
    return create_diagonal(std::move(weights), std::move(means), std::move(variances));
  return create(std::move(weights), std::move(means), std::move(covariances));
}

} // namespace vctk
