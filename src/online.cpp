/**
 * @file online.cpp
 * @brief Transactional updates of centered Gaussian sufficient statistics.
 * @author Watson
 */
#include <vctk/statistics/online.hpp>
#include <vctk/statistics/validation.hpp>

#include <Eigen/Cholesky>

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>
#include <utility>

namespace vctk {
namespace {
using Eigen::Index;
using Eigen::MatrixXd;
using Eigen::VectorXd;

std::unexpected<Error> invalid(std::string message) {
  return std::unexpected(Error{ErrorCode::InvalidArgument, std::move(message)});
}

OnlineComponent empty_component(std::uint64_t id, Index d) {
  return {id, 0.0, VectorXd::Zero(d), MatrixXd::Zero(d, d)};
}

// Weighted parallel variance identity. The incoming within-group scatter
// is added separately so a point observation needs no D×D temporary.
template <class Mean>
void absorb(OnlineComponent &target, double mass, const Mean &mean, VectorXd &delta) {
  if (mass == 0.0)
    return;
  if (target.mass == 0.0) {
    target.mean = mean;
    target.mass = mass;
    return;
  }
  const double total = target.mass + mass;
  delta = mean - target.mean;
  target.mean += (mass / total) * delta;
  delta *= std::sqrt((target.mass / total) * mass);
  target.scatter.noalias() += delta * delta.transpose();
  target.mass = total;
}

// Stored batches are prefixes of the active ID sequence. Birth appends,
// retirement removes the same index in every batch containing that ID.
void append_batch(std::vector<OnlineComponent> &running,
                  const std::vector<OnlineComponent> &incoming, double forgetting,
                  VectorXd &delta) {
  for (std::size_t i = 0; i < incoming.size(); ++i) {
    auto &target = running[i];
    target.mass *= forgetting;
    if (target.mass == 0.0) {
      target.mean.setZero();
      target.scatter.setZero();
    } else {
      target.scatter *= forgetting;
    }
    absorb(target, incoming[i].mass, incoming[i].mean, delta);
    target.scatter += incoming[i].scatter;
  }
}

} // namespace

Result<void> validate_covariances(Index rows, Index dimension,
                                  std::span<const MatrixXd> covariances) {
  if (rows < 0 || dimension <= 0)
    return invalid("Invalid observation dimensions");
  if (covariances.empty())
    return {};
  if (covariances.size() != static_cast<std::size_t>(rows))
    return invalid("Expected one covariance per observation");
  Eigen::LDLT<MatrixXd> factor(dimension);
  for (std::size_t i = 0; i < covariances.size(); ++i) {
    const auto &c = covariances[i];
    if (c.rows() != dimension || c.cols() != dimension || !c.allFinite() || c != c.transpose())
      return invalid("Expected a finite symmetric D by D covariance at row " +
                     std::to_string(i));
    factor.compute(c);
    if (factor.info() != Eigen::Success || !factor.isPositive() ||
        !factor.matrixLDLT().allFinite())
      return invalid("Expected a positive-semidefinite covariance at row " +
                     std::to_string(i));
  }
  return {};
}

OnlineGaussianMixture::OnlineGaussianMixture(Index dimension, OnlineOptions options)
    : dimension_(dimension), options_(options) {}

Result<OnlineGaussianMixture> OnlineGaussianMixture::create(Index dimension, Index components,
                                                            OnlineOptions options) {
  constexpr Index limit = std::numeric_limits<Index>::max() / sizeof(double);
  if (dimension <= 0 || dimension > limit / dimension || components <= 0 ||
      components > std::numeric_limits<int>::max())
    return invalid("Invalid online mixture dimensions");
  if (!(options.forgetting > 0.0 && options.forgetting <= 1.0))
    return invalid("Forgetting factor must lie in (0, 1]");
  if (!std::isfinite(options.covariance_ridge) || options.covariance_ridge < 0)
    return invalid("Covariance ridge must be finite and nonnegative");

  OnlineGaussianMixture result(dimension, options);
  result.statistics_.reserve(components);
  for (Index k = 0; k < components; ++k)
    result.statistics_.push_back(empty_component(result.next_id_++, dimension));
  return result;
}

Result<void> OnlineGaussianMixture::update(Eigen::Ref<const MatrixXd> x,
                                           Eigen::Ref<const MatrixXd> q,
                                           std::span<const MatrixXd> covariances) {
  if (x.rows() == 0 || x.cols() != dimension_ || !x.allFinite())
    return invalid("Expected a nonempty finite N by D observation matrix");
  if (q.rows() != x.rows() || static_cast<std::size_t>(q.cols()) != statistics_.size() ||
      !q.allFinite() || (q.array() < 0).any() ||
      ((q.rowwise().sum().array() - 1.0).abs() > 1e-10).any())
    return invalid("Expected N by K nonnegative assignments with unit row sums");
  if (auto valid = validate_covariances(x.rows(), dimension_, covariances); !valid)
    return valid;
  return accumulate(x, q, covariances);
}

Result<void> OnlineGaussianMixture::update_posterior(Eigen::Ref<const MatrixXd> x,
                                                     std::span<const MatrixXd> covariances) {
  if (x.rows() == 0)
    return invalid("Cannot update with an empty batch");
  const auto prior = model();
  if (!prior)
    return std::unexpected(prior.error());
  const auto q = prior->expected_responsibilities(x, covariances);
  if (!q)
    return std::unexpected(q.error());
  return accumulate(x, *q, covariances);
}

Result<void> OnlineGaussianMixture::accumulate(Eigen::Ref<const MatrixXd> x,
                                               Eigen::Ref<const MatrixXd> q,
                                               std::span<const MatrixXd> covariances) {
  Batch batch;
  batch.reserve(statistics_.size());
  VectorXd delta(dimension_);
  for (Index k = 0; k < q.cols(); ++k) {
    auto &part = batch.emplace_back(empty_component(statistics_[k].id, dimension_));
    for (Index i = 0; i < x.rows(); ++i) {
      if (q(i, k) == 0.0)
        continue;
      absorb(part, q(i, k), x.row(i).transpose(), delta);
      if (!covariances.empty())
        part.scatter += q(i, k) * covariances[i];
    }
  }

  // Build the next state separately. Replaying summaries when evicting
  // avoids subtracting two nearly equal, potentially large scatter matrices.
  const bool evict = options_.window_batches > 0 && history_.size() == options_.window_batches;
  Batch next;
  if (evict) {
    next.reserve(statistics_.size());
    for (const auto &c : statistics_)
      next.push_back(empty_component(c.id, dimension_));
    for (std::size_t i = 1; i < history_.size(); ++i)
      append_batch(next, history_[i], options_.forgetting, delta);
  } else {
    next = statistics_;
  }
  append_batch(next, batch, options_.forgetting, delta);
  for (const auto &c : next) {
    if (!std::isfinite(c.mass) || !c.mean.allFinite() || !c.scatter.allFinite())
      return std::unexpected(Error{ErrorCode::NumericalFailure,
                                   "Online statistics exceeded the representable range"});
  }
  if (options_.window_batches > 0) {
    history_.push_back(std::move(batch));
    if (evict)
      history_.pop_front();
  }
  statistics_.swap(next);
  return {};
}

Result<GaussianMixture> OnlineGaussianMixture::model() const {
  const Index k = static_cast<Index>(statistics_.size());
  VectorXd weights(k);
  MatrixXd means(k, dimension_);
  std::vector<MatrixXd> covariances;
  covariances.reserve(statistics_.size());
  for (Index i = 0; i < k; ++i) {
    const auto &c = statistics_[i];
    if (c.mass == 0.0)
      return invalid("Assign mass to empty component " + std::to_string(c.id) +
                     " or retire it before exporting");
    weights(i) = c.mass;
    means.row(i) = c.mean.transpose();
    auto &cov = covariances.emplace_back(c.scatter / c.mass);
    cov.diagonal().array() += options_.covariance_ridge;
  }
  return GaussianMixture::create(std::move(weights), std::move(means), std::move(covariances));
}

Result<std::uint64_t> OnlineGaussianMixture::birth() {
  if (statistics_.size() == std::numeric_limits<int>::max() ||
      next_id_ == std::numeric_limits<std::uint64_t>::max())
    return invalid("Online component capacity exhausted");
  statistics_.push_back(empty_component(next_id_, dimension_));
  return next_id_++;
}

Result<void> OnlineGaussianMixture::retire(std::uint64_t id) {
  const auto pos = std::ranges::find(statistics_, id, &OnlineComponent::id);
  if (pos == statistics_.end() || statistics_.size() == 1)
    return invalid("Retirement requires a known ID and another active component");
  const auto offset = pos - statistics_.begin();
  for (auto &batch : history_) {
    if (static_cast<std::size_t>(offset) < batch.size())
      batch.erase(batch.begin() + offset);
  }
  statistics_.erase(pos);
  return {};
}

} // namespace vctk
