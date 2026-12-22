/**
 * @file merge.hpp
 * @brief Heuristic matching and pooling of Gaussian components across batches.
 * @author Watson
 */
#pragma once

#include <vctk/inference/fit.hpp>

#include <Eigen/Core>

#include <cstddef>
#include <vector>

/// @brief Heuristic matching and pooling of Gaussian batches.
namespace vctk::merge {

/// @brief A Gaussian component retained across batches.
/// Components from hard assignments may omit effective_count. In that case
/// component_obs supplies the mass for all merge calculations.
struct MixtureComponent {
  int total_obs{0}; ///< Observations processed, including discarded components.
  int component_obs{0};        ///< Rounded component count.
  double weight{0.0};          ///< Probability among retained components.
  Eigen::RowVectorXd mean;     ///< Component mean.
  Eigen::MatrixXd cov;         ///< Component covariance.
  double effective_count{0.0}; ///< Fractional mass, zero uses component_obs.
};

/// @brief Result of the historical Mahalanobis lookup.
struct ObservationModel {
  MixtureComponent component; ///< Selected component.
  double score{0.0};          ///< Heuristic match score.
};

/// @brief Compare covariances using a relative Frobenius norm threshold.
/// The alpha parameter tunes a heuristic and has no significance-level
/// interpretation.
[[nodiscard]] bool checkCovarianceEquivalent(const MixtureComponent &prior,
                                             const MixtureComponent &test,
                                             double alpha);

/// @brief Compare means by Mahalanobis distance under their average covariance.
[[nodiscard]] bool checkMeanEquivalent(const MixtureComponent &prior,
                                       const MixtureComponent &test,
                                       double alpha);

/// @brief Require both covariance and mean similarity.
[[nodiscard]] bool checkComponentEquivalent(const MixtureComponent &prior,
                                            const MixtureComponent &test,
                                            double alpha);

/// @brief Read mixing probabilities in component order.
[[nodiscard]] std::vector<double>
getPriorWeights(const std::vector<MixtureComponent> &gmm);

/// @brief Add hard assignment counts and normalize over retained mass.
[[nodiscard]] std::vector<MixtureComponent>
updateObs(std::vector<MixtureComponent> gmm, const std::vector<int> &num_obs);

/// @brief Keep the largest effective counts and normalize their weights.
/// Truncation preserves each surviving component's original mass.
[[nodiscard]] std::vector<MixtureComponent>
pruneMixtureModel(std::vector<MixtureComponent> gmm, std::size_t trunc_level);

/// @brief Greedily match a batch to a prior model and pool the matched moments.
/// The order of components can affect matching. The controls are heuristic.
/// @param data Finite N×D batch.
/// @param prior_model Retained components of earlier batches.
/// @param fit Gaussian fit for data. Each component contributes its parameter
/// mass from the fitting step that produced its mean and covariance. Counts
/// below two are excluded. Retained covariances are exported as dense matrices.
/// @param alpha Similarity control strictly between zero and one.
/// @param trunc_level Maximum number of retained components.
[[nodiscard]] std::vector<MixtureComponent>
mergeMixtureModel(Eigen::Ref<const Eigen::MatrixXd> data,
                  const std::vector<MixtureComponent> &prior_model,
                  const GaussianFit &fit, double alpha,
                  std::size_t trunc_level);

/// @brief Select by log floored weight minus half the squared Mahalanobis
/// distance. This heuristic omits covariance determinants. Use
/// vctk::GaussianMixture::predict for Gaussian maximum posterior selection.
[[nodiscard]] ObservationModel
getMixtureComponent(const std::vector<MixtureComponent> &gmm,
                    Eigen::Ref<const Eigen::VectorXd> observation);

} // namespace vctk::merge
