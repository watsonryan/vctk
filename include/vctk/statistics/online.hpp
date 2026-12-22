/**
 * @file online.hpp
 * @brief Streaming Gaussian statistics with stable component identities.
 * @author Watson
 */
#pragma once

#include <vctk/mixture/model.hpp>

#include <cstddef>
#include <cstdint>
#include <deque>
#include <span>
#include <vector>

namespace vctk {

/// @brief Decay, retention and export policy for an online mixture.
struct OnlineOptions {
  /// Multiply previous masses and scatters by this factor in (0, 1] per batch.
  double forgetting{1.0};
  /// Number of latest successful batches to keep. Zero means unlimited.
  std::size_t window_batches{0};
  /// Nonnegative diagonal term added to the exported covariance only.
  double covariance_ridge{0.0};
};

/// @brief Sufficient statistics for one active component.
struct OnlineComponent {
  std::uint64_t id;        ///< Stable identifier, never reused in a stream.
  double mass;             ///< Effective count including decay.
  Eigen::VectorXd mean;    ///< Weighted mean, zero for an empty component.
  Eigen::MatrixXd scatter; ///< Centered sum including within-row covariance.
};

/// @brief Accumulate Gaussian statistics from fixed or inferred assignments.
///
/// Updates commit only on success. Copy the accumulator for a checkpoint.
/// Calls that modify it require exclusive access. The finite window holds
/// batch summaries instead of samples or responsibility matrices.
class OnlineGaussianMixture {
public:
  /// @brief Create empty statistics for K components with IDs 0 through K−1.
  /// @param dimension Positive feature count D.
  /// @param components Initial number of components K, at least one.
  /// @param options Per-batch forgetting, retention and regularization.
  [[nodiscard]] static Result<OnlineGaussianMixture>
  create(Eigen::Index dimension, Eigen::Index components, OnlineOptions options = {});

  /// @brief Add a nonempty batch with caller-supplied assignments.
  /// @param observations N×D matrix of finite observation means.
  /// @param responsibilities N×K nonnegative probabilities in statistics()
  /// order. The absolute row-sum tolerance is 1e-10.
  /// @param covariances Optional N within-observation covariances, each
  /// finite, exactly symmetric and positive semidefinite.
  [[nodiscard]] Result<void> update(Eigen::Ref<const Eigen::MatrixXd> observations,
                                    Eigen::Ref<const Eigen::MatrixXd> responsibilities,
                                    std::span<const Eigen::MatrixXd> covariances = {});

  /// @brief Infer assignments from the pre-update model and absorb one batch.
  /// @param observations N×D matrix of finite observation means.
  /// @param covariances Optional N within-observation covariances. These
  /// enter both expected log scores and the accumulated scatter.
  [[nodiscard]] Result<void>
  update_posterior(Eigen::Ref<const Eigen::MatrixXd> observations,
                   std::span<const Eigen::MatrixXd> covariances = {});

  /// @brief Snapshot of the normalized mixture in current component order.
  /// @return An error if any mass is zero or a covariance is unusable.
  [[nodiscard]] Result<GaussianMixture> model() const;

  /// @brief Active components in responsibility-column order.
  [[nodiscard]] const std::vector<OnlineComponent> &statistics() const noexcept {
    return statistics_;
  }

  /// @brief Append an empty component and return its unique ID.
  /// Use update() to assign positive mass before the next model() call.
  [[nodiscard]] Result<std::uint64_t> birth();

  /// @brief Drop the specified component and its history.
  /// @return An error for an unknown ID or retirement of the last component.
  [[nodiscard]] Result<void> retire(std::uint64_t id);

private:
  using Batch = std::vector<OnlineComponent>;
  OnlineGaussianMixture(Eigen::Index dimension, OnlineOptions options);
  Result<void> accumulate(Eigen::Ref<const Eigen::MatrixXd> observations,
                          Eigen::Ref<const Eigen::MatrixXd> responsibilities,
                          std::span<const Eigen::MatrixXd> covariances);

  Eigen::Index dimension_;
  OnlineOptions options_;
  std::uint64_t next_id_{0};
  Batch statistics_;
  std::deque<Batch> history_;
};

} // namespace vctk
