/**
 * @file fit.hpp
 * @brief Owning results for batch clustering, uncertainty-aware fitting and
 * warm starts.
 * @author Watson
 */
#pragma once
#include <cstddef>
#include <functional>
#include <span>
#include <vctk/mixture/model.hpp>
#include <vector>

namespace vctk {
/// @brief Execution strategy for component operations.
enum class Execution {
  automatic, ///< Limit teams to useful work and available components.
  serial     ///< Use the same serial arithmetic path regardless of OpenMP.
};

/// @brief Progress after fitting and pruning, before applying an accepted
/// split.
struct FitProgress {
  int outer_iteration{}; ///< Zero-based model selection pass.
  int clusters{};        ///< Surviving components before splitting.
  double free_energy{};  ///< Objective from the latest VBEM pass.
  bool pruned{};         ///< Whether this pass removed any components.
  bool split{}; ///< Whether a candidate was accepted for the next pass.
};

/// @brief Dense Gaussian posterior just before the final consistency update.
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

/// @brief Floating-point and split kernels used by batch inference.
enum class Arithmetic {
  stable, ///< Centered scatter and direct stick tails.
  historical_vdp, ///< Serial dense VDP on unweighted exact observations.
  stable_projected ///< Stable full Gaussians with observation-oriented splits.
};

/// @brief Controls shared by the four fit functions. Defaults to consistent
/// reporting.
struct FitOptions {
  int max_components{-1};  ///< Positive component limit or -1.
  int max_iterations{300}; ///< Positive iteration limit per fit or -1.
  double tolerance{1.e-5}; ///< Relative convergence threshold.
  Execution execution{
      Execution::automatic}; ///< Serial or workload-dependent scheduling.
  int n_threads{}; ///< Requested upper bound, zero uses the runtime limit.
  double prior_width{1.}; ///< Positive prior scale.
  bool record_history{};  ///< Keep per-iteration objectives of the main fits.
  int split_refine_iters{15};  ///< Local proposal budget.
  int split_evaluate_iters{1}; ///< Full-data evaluation budget.
  double pruning_cutoff{.1};   ///< Remove components below this effective mass.
  double min_split_improvement{1.e-5}; ///< Required relative energy gain.
  int min_split_cluster_obs{4};   ///< Minimum effective mass for a split trial.
  int min_split_partition_obs{2}; ///< Minimum distinct rows on each side.
  double fenergy_delta{1.e-6}; ///< Permitted relative increase in free energy.
  double absolute_tolerance{1.e-12}; ///< Absolute tolerance near zero.
  bool sparse{
      false}; ///< Skip components with mass below zero_cutoff during search.
  double zero_cutoff{.1}; ///< Activation threshold for sparse updates.
  bool verbose{
      false}; ///< Write model selection progress to the diagnostic stream.
  PosteriorPolicy posterior_policy{
      PosteriorPolicy::consistent}; ///< Parameter reporting stage.
  /// Called after each model selection pass. Throw to cancel the fit.
  std::function<void(const FitProgress &)> progress_callback{};
  /// Observe the terminal E step before the consistency update. Available
  /// for dense, consistent VDP and BGMM fits. Copy any data needed later.
  std::function<void(const PosteriorSnapshot &)> posterior_callback{};
  /// Best-effort failure notification. A throwing observer cannot mask the
  /// error.
  std::function<void(const ErrorContext &)> error_callback{};
  Arithmetic arithmetic{Arithmetic::stable}; ///< Independent of posterior reporting.
};

/// @brief Optional borrowed inputs. Keep backing storage alive throughout the
/// call.
struct FitInputs {
  std::span<const double>
      weights{}; ///< N positive frequency weights. Empty means unit mass.
  std::span<const Eigen::MatrixXd>
      covariances{}; ///< Per-row conditional feature covariance for full
                     ///< Gaussians.
  const Eigen::MatrixXd
      *initial{}; ///< Optional normalized N×K responsibilities to warm start.
};

/// @brief One objective sample, recorded before pruning and final consistency
/// updates.
struct Iteration {
  int pass{};         ///< Model selection pass starting at zero.
  int components{};   ///< Active model size.
  double objective{}; ///< Variational free energy.
};

/// @brief Work counters and the state described by the returned fit.
struct FitDiagnostics {
  double
      objective{}; ///< Final consistent energy or pre-pruning terminal energy.
  PosteriorPolicy posterior_policy{
      PosteriorPolicy::consistent}; ///< Stage used for the model.
  bool converged{}; ///< True if the last main fit reached tolerance before its
                    ///< cap.
  std::size_t iterations{}; ///< VBEM passes including candidate fits, excluding
                            ///< finalization.
  std::size_t accepted_splits{}; ///< Accepted candidate evaluations.
  std::size_t
      rejected_splits{}; ///< Evaluated proposals that failed acceptance.
  std::size_t pruned_components{}; ///< Total number removed.
  int peak_threads{1};             ///< Largest team observed during the fit.
  /// Counts of the weight posterior. Terminal pruning conditions these on
  /// surviving labels and leaves the parameter counts unchanged.
  Eigen::VectorXd effective_counts;
  Eigen::VectorXd parameter_counts; ///< Mass used to estimate each component.
  Eigen::VectorXd
      expected_log_weights;       ///< Variational E[log pi] in component order.
  std::vector<Iteration> history; ///< Main-fit objectives when requested.
};

/// @brief Fit outputs in matching component order. Owns all storage.
template <class Model> struct FitResult {
  Model model; ///< Fitted mixture with normalized empirical masses.
  Eigen::MatrixXd
      responsibilities; ///< N×K variational assignment probabilities.
  FitDiagnostics
      diagnostics; ///< Objective, convergence, masses and work counters.
};

/// @brief Finite mixture of independent exponentials.
struct ExponentialMixture {
  Eigen::VectorXd weights; ///< Normalized effective counts.
  Eigen::MatrixXd rates;   ///< K×D posterior expected rates.
};
using GaussianFit =
    FitResult<GaussianMixture>; ///< Gaussian fit with inverse expected
                                ///< precision as covariance.
using ExponentialFit =
    FitResult<ExponentialMixture>; ///< Exponential fit with estimated rates.

/// @brief Fit a stick-breaking Gaussian mixture with one finite observation per
/// row.
/// @return An owning fit or a categorized validation or numerical error.
[[nodiscard]] Result<GaussianFit> fit_vdp(Eigen::Ref<const Eigen::MatrixXd> x,
                                          const FitOptions &options = {},
                                          FitInputs inputs = {});
/// @brief Fit a finite full-covariance Gaussian mixture with Dirichlet weights.
[[nodiscard]] Result<GaussianFit> fit_bgmm(Eigen::Ref<const Eigen::MatrixXd> x,
                                           const FitOptions &options = {},
                                           FitInputs inputs = {});
/// @brief Fit a finite diagonal Gaussian mixture to point observations.
/// @return A compact model with K×D variances, assignments and diagnostics.
[[nodiscard]] Result<GaussianFit> fit_dgmm(Eigen::Ref<const Eigen::MatrixXd> x,
                                           const FitOptions &options = {},
                                           FitInputs inputs = {});
/// @brief Fit a finite exponential mixture to nonnegative point observations.
[[nodiscard]] Result<ExponentialFit>
fit_bemm(Eigen::Ref<const Eigen::MatrixXd> x, const FitOptions &options = {},
         FitInputs inputs = {});
} // namespace vctk
