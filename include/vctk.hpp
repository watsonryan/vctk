/**
 * @file vctk.hpp
 * @brief Transactional variational learners and observers for C++ callers.
 * @author Watson
 */
#pragma once
#include "distributions.hpp"
#include "merge.hpp"
#include <Eigen/Core>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vctk/core/error.hpp>
#include <vector>

namespace vctk {
inline constexpr double PRIORVAL =
    1.; ///< Default prior scale in feature units.

/// @brief Progress after fitting and pruning, before applying an accepted
/// split.
struct LearnProgress {
  int outer_iteration{}; ///< Zero-based model selection pass.
  int clusters{};        ///< Surviving components before splitting.
  double free_energy{};  ///< Objective from the latest VBEM pass.
  bool pruned{};         ///< Whether this pass removed any components.
  bool split{}; ///< Whether a candidate was accepted for the next pass.
};

/// @brief Location and state of an interrupted fit.
struct ErrorContext {
  std::string algorithm; ///< Learner entry point.
  std::string phase;     ///< Stage that failed.
  /// Zero-based pass during fitting, completed pass count for the posterior
  /// callback and finalization.
  int outer_iteration{};
  int clusters{};        ///< Number of fitted components.
  double free_energy{};  ///< Last computed objective.
  std::string message;   ///< Diagnostic detail.
};

/// @brief Fit failure with machine-readable cause and diagnostic state.
class RuntimeError : public std::runtime_error {
public:
  /// @brief Preserve the diagnostic for both what() and structured callers.
  RuntimeError(ErrorCode code, ErrorContext context)
      : std::runtime_error(context.message), code_(code),
        context_(std::move(context)) {}
  /// @brief Failure category.
  [[nodiscard]] ErrorCode code() const noexcept { return code_; }
  /// @brief State at failure.
  [[nodiscard]] const ErrorContext &context() const noexcept {
    return context_;
  }

private:
  ErrorCode code_;
  ErrorContext context_;
};

/// @brief Dense Gaussian posterior just before the optional consistency update.
struct PosteriorSnapshot {
  Eigen::MatrixXd responsibilities; ///< Terminal categorical probabilities.
  Eigen::MatrixXd parameter_responsibilities; ///< Probabilities used to
                                              ///< estimate parameters.
  Eigen::VectorXd effective_counts;   ///< Parameter masses in component order.
  std::vector<Eigen::VectorXd> means; ///< Posterior locations.
  std::vector<Eigen::MatrixXd>
      covariances;    ///< Inverses of expected precisions.
  double objective{}; ///< Variational free energy at the terminal E step.
};

/// @brief Defines which posterior the public learner returns.
enum class PosteriorPolicy {
  terminal,  ///< Keep last parameter update and pre-pruning objective.
  consistent ///< Refit parameters and evaluate energy at the returned
             ///< assignments.
};

/// @brief Solver controls shared by the four exception-based entry points.
struct VbemOptions {
  int max_vbem_iters{-1}; ///< Per-fit iteration budget, -1 for unlimited.
  int split_refine_iters{15}; ///< Local passes on the proposed partition.
  int max_clusters{-1};       ///< Component budget, or -1 for unlimited.
  int n_threads{0}; ///< Upper bound on workers, zero selects automatically.
  std::uint64_t random_seed{0};   ///< Reserved for stochastic extensions.
  int min_split_cluster_obs{4};   ///< Minimum effective mass to try a split.
  int min_split_partition_obs{2}; ///< Minimum distinct rows on each side.
  double converge{1.e-5};         ///< Relative convergence tolerance.
  double fenergy_delta{1.e-6};    ///< Permitted relative objective increase.
  double zero_cutoff{.1};         ///< Sparse activation mass.
  double prune_zero_cutoff{.1};   ///< Minimum retained mass.
  double min_split_improvement{
      1.e-5};                ///< Required relative objective reduction.
  bool deterministic{false}; ///< Force serial calculations.
  bool sparse{false};        ///< Skip components below zero_cutoff.
  bool verbose{false};       ///< Write outer progress to the diagnostic stream.
  std::function<void(const LearnProgress &)>
      progress_callback{}; ///< Throw to abort the fit.
  std::function<void(const ErrorContext &)>
      error_callback{};        ///< Best-effort failure observer.
  int split_evaluate_iters{1}; ///< Full-data passes for a split proposal.
  PosteriorPolicy posterior_policy{
      PosteriorPolicy::terminal}; ///< Parameter reporting policy.
  std::function<void(const PosteriorSnapshot &)>
      posterior_callback{}; ///< Dense consistent full-covariance fits only.
  double absolute_tolerance{
      1.e-12}; ///< Absolute objective tolerance near zero.
};

/// @brief Fit a Gaussian mixture with stick-breaking weights.
/// @param X Finite N×D observations in rows.
/// @param qZ Output N×K assignment probabilities.
/// @param weights Output weight posterior.
/// @param clusters Output component posteriors in assignment column order.
/// @param clusterprior Positive prior scale.
/// @param opts Solver controls and observers.
/// @return Free energy at the specified posterior stage.
/// @throws std::invalid_argument Invalid data or configuration.
/// @throws RuntimeError Numerical or observer failure. All outputs stay
/// unchanged on failure.
[[nodiscard]] double learnVDP(Eigen::Ref<const Eigen::MatrixXd> X,
                              Eigen::MatrixXd &qZ,
                              distributions::StickBreak &weights,
                              std::vector<distributions::GaussWish> &clusters,
                              double clusterprior = PRIORVAL,
                              const VbemOptions &opts = {});

/// @brief Fit as in learnVDP with one symmetric positive semidefinite D×D
/// covariance per row. Conditional feature uncertainty contributes to scatter
/// and expected log likelihood.
[[nodiscard]] double
learnVDPUncertain(Eigen::Ref<const Eigen::MatrixXd> X,
                  const std::vector<Eigen::MatrixXd> &covariance,
                  Eigen::MatrixXd &qZ, distributions::StickBreak &weights,
                  std::vector<distributions::GaussWish> &clusters,
                  double clusterprior = PRIORVAL, const VbemOptions &opts = {});

/// @brief Fit a full-covariance Gaussian mixture with Dirichlet weights using
/// the learnVDP output contract.
[[nodiscard]] double learnBGMM(Eigen::Ref<const Eigen::MatrixXd> X,
                               Eigen::MatrixXd &qZ,
                               distributions::Dirichlet &weights,
                               std::vector<distributions::GaussWish> &clusters,
                               double clusterprior = PRIORVAL,
                               const VbemOptions &opts = {});

/// @brief Fit a diagonal Gaussian mixture with Dirichlet weights using the
/// learnVDP output contract.
[[nodiscard]] double learnDGMM(Eigen::Ref<const Eigen::MatrixXd> X,
                               Eigen::MatrixXd &qZ,
                               distributions::Dirichlet &weights,
                               std::vector<distributions::NormGamma> &clusters,
                               double clusterprior = PRIORVAL,
                               const VbemOptions &opts = {});

/// @brief Fit independent exponential features on nonnegative observations with
/// Dirichlet weights.
[[nodiscard]] double learnBEMM(Eigen::Ref<const Eigen::MatrixXd> X,
                               Eigen::MatrixXd &qZ,
                               distributions::Dirichlet &weights,
                               std::vector<distributions::ExpGamma> &clusters,
                               double clusterprior = PRIORVAL,
                               const VbemOptions &opts = {});
} // namespace vctk
