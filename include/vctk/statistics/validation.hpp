/**
 * @file validation.hpp
 * @brief Shared validation of within-observation uncertainty.
 * @author Watson
 */
#pragma once

#include <vctk/core/error.hpp>

#include <Eigen/Core>

#include <span>

namespace vctk {

/// @brief Validate within-observation covariances without modifying them.
/// @param rows Number of observations N.
/// @param dimension Number of features D.
/// @param covariances Empty for points, or N finite exactly symmetric D×D
/// positive-semidefinite matrices. Rank-deficient matrices are accepted.
/// @return An invalid-argument error on failure, including the failing row.
[[nodiscard]] Result<void> validate_covariances(Eigen::Index rows, Eigen::Index dimension,
                                                std::span<const Eigen::MatrixXd> covariances);

} // namespace vctk
