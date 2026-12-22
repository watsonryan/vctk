/**
 * @file probutils.hpp
 * @brief Statistical reductions, special functions and symmetric matrix
 * operations.
 * @author Watson
 */
#pragma once

#include <Eigen/Core>
#include <vector>

/// @brief Statistical reductions and symmetric matrix operations.
namespace probutils {

using Index = Eigen::Index; ///< Eigen index for matrix dimensions.

// ═════════════════════════════════════════════════════════════════════════════
//  1. statistics
// ═════════════════════════════════════════════════════════════════════════════

/// @brief Sample mean, weighted by row count for grouped data.
[[nodiscard]] Eigen::RowVectorXd mean(Eigen::Ref<const Eigen::MatrixXd> X);

/// @brief Sample mean, weighted by row count for grouped data.
[[nodiscard]] Eigen::RowVectorXd mean(const std::vector<Eigen::MatrixXd> &X);

/// @brief Unbiased sample variance followed by the elementwise square root.
[[nodiscard]] Eigen::RowVectorXd stdev(Eigen::Ref<const Eigen::MatrixXd> X);

/// @brief Sample covariance with Bessel correction over all rows.
[[nodiscard]] Eigen::MatrixXd cov(Eigen::Ref<const Eigen::MatrixXd> X);

/// @brief Sample covariance with Bessel correction over all rows.
[[nodiscard]] Eigen::MatrixXd cov(const std::vector<Eigen::MatrixXd> &X);

// ═════════════════════════════════════════════════════════════════════════════
// 2. Distance & log‑sum utilities
// ═════════════════════════════════════════════════════════════════════════════

/// @brief Squared Mahalanobis distance from mu using positive definite
/// covariance A.
[[nodiscard]] Eigen::VectorXd mahaldist(Eigen::Ref<const Eigen::MatrixXd> X,
                                        Eigen::Ref<const Eigen::RowVectorXd> mu,
                                        Eigen::Ref<const Eigen::MatrixXd> A);

/// @brief Compute squared Mahalanobis distances with a cached Cholesky factor.
/// @param X Observations, one per row.
/// @param mu Reference mean.
/// @param lower Lower triangle of the Cholesky factor of the covariance.
/// @pre The factor is finite with positive diagonal. The upper triangle is
/// ignored.
[[nodiscard]] Eigen::VectorXd
mahaldist_from_cholesky(Eigen::Ref<const Eigen::MatrixXd> X,
                        Eigen::Ref<const Eigen::RowVectorXd> mu,
                        Eigen::Ref<const Eigen::MatrixXd> lower);

/// @brief Logarithm of the sum of exponentials for each nonempty row.
[[nodiscard]] Eigen::VectorXd logsumexp(Eigen::Ref<const Eigen::MatrixXd> X);

// ═════════════════════════════════════════════════════════════════════════════
// 3. Linear‑algebra helpers
// ═════════════════════════════════════════════════════════════════════════════

/**
 *  @brief  Compute the dominant eigenpair of a real symmetric matrix.
 *
 *  @param  A       nonempty finite symmetric matrix.
 *  @param  eigvec  (output) dominant eigen‑vector.
 *  @return         eigenvalue of greatest magnitude.
 *  @throws         std::invalid_argument on empty, nonfinite or nonsquare
 * input.
 *  @throws std::runtime_error on solver failure.
 */
[[nodiscard]] double eigpower(Eigen::Ref<const Eigen::MatrixXd> A,
                              Eigen::VectorXd &eigvec);

/**
 *  @brief  Natural logarithm of |det(A)| for a positive‑definite matrix.
 *  @throws std::invalid_argument if A is non‑square or not positive definite.
 */
[[nodiscard]] double logdet(Eigen::Ref<const Eigen::MatrixXd> A);

// ═════════════════════════════════════════════════════════════════════════════
// 4. Element‑wise special functions
// ═════════════════════════════════════════════════════════════════════════════

/// @brief Digamma on finite positive inputs. Other inputs yield NaN.
[[nodiscard]] double digamma(double x) noexcept;

/// @brief Apply digamma elementwise.
[[nodiscard]] Eigen::MatrixXd mxdigamma(Eigen::Ref<const Eigen::MatrixXd> X);

/// @brief Apply log absolute gamma elementwise.
[[nodiscard]] Eigen::MatrixXd mxlgamma(Eigen::Ref<const Eigen::MatrixXd> X);

} // namespace probutils
