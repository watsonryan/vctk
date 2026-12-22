/**
 * @file model.hpp
 * @brief Finite Gaussian mixtures for scoring and conditioning.
 * @author Watson
 */
#pragma once

#include <vctk/core/error.hpp>

#include <Eigen/Core>

#include <iosfwd>
#include <memory>
#include <span>
#include <vector>

namespace vctk {

/// @brief Moments of a distribution over D coordinates.
struct GaussianMoments {
  Eigen::VectorXd mean;       ///< D-dimensional expectation.
  Eigen::MatrixXd covariance; ///< Within- and between-component covariance.
};

/// @brief Immutable Gaussian mixture with full or diagonal component covariances.
///
/// Rows of observations and means follow the same feature order. All scoring
/// methods use normalized Gaussian densities, including covariance
/// determinants. Component indices are zero-based and follow the order supplied
/// to create(). Concurrent queries on the same model use independent scratch
/// storage.
class GaussianMixture {
public:
  /// @brief Validate the mixture, normalize its weights and prepare it for
  /// queries.
  /// @param weights K finite nonnegative masses, at least one positive.
  /// @param means K×D finite matrix, with K and D positive.
  /// @param covariances K symmetric positive-definite D×D matrices.
  /// @return The model or an error for invalid inputs or unrepresentable
  /// moments.
  [[nodiscard]] static Result<GaussianMixture>
  create(Eigen::VectorXd weights, Eigen::MatrixXd means, std::vector<Eigen::MatrixXd> covariances);

  /// @brief Create a diagonal mixture using O(KD) storage and setup work.
  /// @param weights K finite nonnegative masses, at least one positive.
  /// @param means K×D finite matrix, with K and D positive.
  /// @param variances K×D matrix of finite positive variances in feature order.
  /// @return A model with independent features within each component.
  [[nodiscard]] static Result<GaussianMixture>
  create_diagonal(Eigen::VectorXd weights, Eigen::MatrixXd means, Eigen::MatrixXd variances);

  /// @brief Number of components K, including any with zero weight.
  [[nodiscard]] Eigen::Index size() const noexcept { return weights_.size(); }
  /// @brief Number of features D.
  [[nodiscard]] Eigen::Index dimension() const noexcept { return means_.cols(); }
  /// @brief Normalized mixing probabilities in component order.
  [[nodiscard]] const Eigen::VectorXd &weights() const noexcept { return weights_; }
  /// @brief K×D matrix of component means.
  [[nodiscard]] const Eigen::MatrixXd &means() const noexcept { return means_; }
  /// @brief True for a model stored in compact diagonal form.
  [[nodiscard]] bool is_diagonal() const noexcept { return static_cast<bool>(diagonal_); }
  /// @brief K×D component variances for compact models, empty for full models.
  [[nodiscard]] const Eigen::MatrixXd &diagonal_variances() const noexcept;
  /// @brief Full D×D component covariances in component order.
  /// On a diagonal model the first call allocates and caches K dense matrices.
  [[nodiscard]] const std::vector<Eigen::MatrixXd> &covariances() const;

  /// @brief Maximum posterior component for each row of a finite N×D batch.
  /// @return N component indices. Ties go to the first matching component.
  [[nodiscard]] Result<Eigen::VectorXi>
  predict(Eigen::Ref<const Eigen::MatrixXd> observations) const;

  /// @brief Posterior component probabilities for each row of a finite N×D
  /// batch.
  /// @return An N×K matrix with each row summing to one.
  [[nodiscard]] Result<Eigen::MatrixXd>
  responsibilities(Eigen::Ref<const Eigen::MatrixXd> observations) const;

  /// @brief Normalize expected component log scores for uncertain observations.
  /// @param observations N×D matrix of finite observation means.
  /// @param covariances Empty for ordinary responsibilities, or N symmetric
  /// positive-semidefinite matrices C. Each log score includes the term
  /// −trace(precision × C)/2.
  [[nodiscard]] Result<Eigen::MatrixXd>
  expected_responsibilities(Eigen::Ref<const Eigen::MatrixXd> observations,
                            std::span<const Eigen::MatrixXd> covariances) const;

  /// @brief Natural log of the mixture density for each row of a finite N×D
  /// batch.
  [[nodiscard]] Result<Eigen::VectorXd>
  log_density(Eigen::Ref<const Eigen::MatrixXd> observations) const;

  /// @brief Mean log density in nats per observation for a nonempty batch.
  [[nodiscard]] Result<double> score(Eigen::Ref<const Eigen::MatrixXd> observations) const;

  /// @brief Mixture mean without materializing a dense covariance.
  [[nodiscard]] const Eigen::VectorXd &mean() const noexcept;
  /// @brief Mean and full covariance including correlations between component means.
  /// For diagonal models the first call caches one D×D matrix independently
  /// of the per-component covariances.
  [[nodiscard]] const GaussianMoments &moments() const;

  /// @brief Condition on given values of a subset of the features.
  /// @param observed Distinct indices of fewer than D coordinates.
  /// @param values One finite value per observed coordinate, in the same order.
  /// @return The mixture on the unobserved coordinates in original feature
  /// order. An empty subset returns an unchanged copy.
  [[nodiscard]] Result<GaussianMixture> conditional(std::span<const Eigen::Index> observed,
                                                    Eigen::Ref<const Eigen::VectorXd> values) const;

  /// @brief Write a locale-independent, round-trip precision text model.
  /// Each record contains a weight, D means and either D×D row-major covariance
  /// entries ("VCTK_GMM 1 K D") or D variances ("VCTK_DGMM 1 K D").
  [[nodiscard]] Result<void> save(std::ostream &output) const;
  /// @brief Load exactly one version 1 model, validating all parameters again.
  [[nodiscard]] static Result<GaussianMixture> load(std::istream &input);

private:
  GaussianMixture() = default;
  struct Diagonal;

  template <typename Consumer>
  Result<void> for_each_row(Eigen::Ref<const Eigen::MatrixXd> observations, Consumer consume,
                            std::span<const Eigen::MatrixXd> covariances = {}) const;

  Eigen::VectorXd weights_;
  Eigen::MatrixXd means_;
  std::vector<Eigen::MatrixXd> covariances_;
  std::vector<Eigen::MatrixXd> factors_;
  Eigen::VectorXd log_coefficients_;
  GaussianMoments moments_;
  std::shared_ptr<Diagonal> diagonal_;
};

} // namespace vctk
