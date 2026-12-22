/**
 * @file error.hpp
 * @brief Error categories and structured context for failed operations.
 * @author Watson
 */
#pragma once

#include <expected>
#include <optional>
#include <string>

/// @brief Variational fitting, mixture models and incremental statistics.
namespace vctk {
/// @brief Reason that a fit, model operation or data transfer failed.
enum class ErrorCode {
  NumericalFailure, ///< Overflow, invalid factorization or undefined objective.
  FreeEnergyIncrease, ///< Objective increased beyond the configured allowance.
  InvalidProbabilities, ///< Responsibilities violated the probability contract.
  CallbackFailure,      ///< An observer interrupted fitting.
  SplitFailure,         ///< A split proposal could not be evaluated.
  PruneFailure, ///< Removing components would leave an unsupported observation.
  InvalidArgument, ///< Invalid shape, value or option.
  IoFailure        ///< A model could not be read or written.
};

/// @brief Location and state of an interrupted fit.
struct ErrorContext {
  std::string algorithm; ///< Learner entry point.
  std::string phase;     ///< Stage that failed.
  /// Zero-based pass during fitting, completed pass count for the posterior
  /// callback and finalization.
  int outer_iteration{};
  int clusters{};       ///< Number of fitted components.
  double free_energy{}; ///< Last computed objective.
  std::string message;  ///< Diagnostic detail.
};

/// @brief Recoverable failure from a value-returning API.
struct Error {
  ErrorCode code;                        ///< Machine-readable category.
  std::string message;                   ///< Human-readable diagnostic.
  std::optional<ErrorContext> context{}; ///< Stage and pass for fit failures.
};

/// @brief A completed operation or an error with diagnostic context.
template <class T> using Result = std::expected<T, Error>;
} // namespace vctk
