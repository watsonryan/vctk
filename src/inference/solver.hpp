/**
 * @file solver.hpp
 * @brief Ownership of a completed variational fit before model construction.
 * @author Watson
 */
#pragma once
#include <distributions.hpp>
#include <vctk/inference/fit.hpp>

namespace vctk::detail {
/// @brief Keep internal distributions private to the inference engine.
template <class C> struct FittedState {
  std::vector<C> components;
  Eigen::MatrixXd assignments;
  FitDiagnostics diagnostics;
};

/// @brief Run the complete fit and publish a state only on success.
template <class W, class C>
Result<FittedState<C>> solve(Eigen::Ref<const Eigen::MatrixXd> x,
                             const FitOptions &options, FitInputs inputs,
                             const char *name);

/// @brief Notify the error observer once, preserving the original failure.
std::unexpected<Error> fit_failure(const FitOptions &options, ErrorCode code,
                                   ErrorContext context);
} // namespace vctk::detail
