/**
 * @file fit.hpp
 * @brief Owning results for batch clustering, uncertainty-aware fitting and
 * warm starts.
 * @author Watson
 */
#pragma once
#include <cstddef>
#include <span>
#include <vector>
#include <vctk/mixture/model.hpp>

namespace vctk {
/// @brief Execution strategy for component operations.
enum class Execution {
  automatic, ///< Limit teams to useful work and available components.
  serial     ///< Use the same serial arithmetic path regardless of OpenMP.
};

/// @brief Options for value-returning learners. Dense fits report consistent
/// posteriors.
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
};
using VdpOptions = FitOptions; ///< Options accepted by fit_vdp.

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
  double objective{}; ///< Complete free energy at returned assignments and
                      ///< parameters.
  bool converged{}; ///< True if the last main fit reached tolerance before its
                    ///< cap.
  std::size_t iterations{}; ///< VBEM passes including candidate fits, excluding
                            ///< finalization.
  std::size_t accepted_splits{}; ///< Accepted candidate evaluations.
  std::size_t
      rejected_splits{}; ///< Evaluated proposals that failed acceptance.
  std::size_t pruned_components{}; ///< Total number removed.
  int peak_threads{1};             ///< Largest team observed during the fit.
  Eigen::VectorXd
      effective_counts; ///< Frequency-weighted sum per assignment column.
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
