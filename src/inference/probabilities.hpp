/**
 * @file probabilities.hpp
 * @brief Check categorical probabilities after each variational E step.
 * @author Watson
 */
#pragma once
#include <Eigen/Core>
#include <vctk/core/error.hpp>

namespace vctk::detail {
/// @brief Check finite, nonnegative, normalized rows using the solver's scratch
/// vector.
[[nodiscard]] inline Result<void>
validate_assignments(Eigen::Ref<const Eigen::MatrixXd> q,
                     Eigen::VectorXd &sums) {
  const auto invalid = [](const char *message) {
    return std::unexpected(Error{ErrorCode::InvalidProbabilities, message});
  };
  if (q.rows() == 0 || q.cols() == 0)
    return invalid("qZ has empty support");
  sums.setZero(q.rows());
  for (Eigen::Index k = 0; k < q.cols(); ++k) {
    if ((q.col(k).array() < -1.e-12).any())
      return invalid("qZ contains negative probabilities");
    sums += q.col(k);
  }
  // A nonfinite probability always produces a nonfinite sum for its row.
  if (!sums.allFinite())
    return invalid("qZ contains NaN or Inf values");
  if ((sums.array() - 1.).abs().maxCoeff() > 1.e-10)
    return invalid("qZ rows are not normalized");
  return {};
}
} // namespace vctk::detail
