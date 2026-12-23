<!--
@file PRODUCTION.md
@brief Interpret variational fits, select execution controls and migrate legacy clients.
@author Watson
-->

# Fitting and operating VCTK

## Architecture

| Boundary | Responsibility |
| --- | --- |
| `include/vctk/inference/fit.hpp` and `src/fit.cpp` | Accept borrowed data and return a model, training assignments and diagnostics by value. |
| `src/cluster.cpp` and `src/inference/` | Validate once, run VBEM, prune and evaluate candidate splits. All four learners use the same control flow. |
| `src/distributions.cpp` and `src/probutils.cpp` | Accumulate centered statistics, update conjugate parameters, factor matrices and evaluate special functions. |
| `include/vctk/mixture/model.hpp` | Own a Gaussian density with cached factors. Queries use local scratch storage. |
| `include/vctk/statistics/online.hpp` | Maintain sufficient statistics and component identity over batches. |
| `include/vctk_c.h` and `adapters/python/` | Translate fit results into C status codes and Python objects or exceptions. |

Keep measurement definitions, feature transforms, coordinate frames and
selection policies in the application. Linking the numerical library
requires no logging, plotting or argument-parsing framework.

## Input conventions

Pass a nonempty finite N by D matrix. Eigen's default column-major
`MatrixXd` matches the native view. BEMM additionally requires nonnegative
features. The prior scale acts in the chosen feature coordinates, so document
feature units and standardization with the fitted model.

```cpp
vctk::FitOptions options;
options.max_components = 8;
options.record_history = true;
auto fit = vctk::fit_vdp(x, options, {
    .weights = frequency,
    .covariances = within,
    .initial = &previous_assignments
});
```

The optional fields borrow storage until the call returns. Omit any field
that does not apply.

- `frequency` has N finite positive entries with finite sum. A row with
  frequency two contributes twice to the sufficient statistics, expected
  log likelihood and entropy. BEMM also uses the frequency-weighted mean
  projection when splitting a subset. Minimum split partition sizes count input
  rows, so expanding duplicates can change eligibility for small groups.
- `within` contains N finite symmetric positive semidefinite D by D matrices.
  In full Gaussian fits a row with mean `x` and covariance `C` contributes
  `x xᵀ + C` to the second moment. Its expected component log score includes
  `−trace(E[precision] C) / 2`. Pass conditional feature moments in the
  coordinates of the fit. This model assumes the uncertainty is already
  known. It does not estimate a measurement noise process.
- `previous_assignments` is an N by K nonnegative finite matrix in the
  same row order as `x`. Each row must sum to one within 1e-10. K must fit
  both the row count and the configured component limit. For a new batch
  obtain an initial partition from `model.responsibilities(new_x)`.

## What a fit reports

The main loop alternates posterior parameter updates and categorical
assignments. A tentative split first runs on its proposed partition and then
on all observations. Lower variational free energy is better for comparable
fits on the same data and priors. For generalization, compare held-out
`model.score(held_out)` in nats per row. Higher scores are better.

By default all four learners use `PosteriorPolicy::consistent`. After pruning
they refit on retained support and finish with a parameter update at the
returned assignments. The final objective includes categorical entropy and
the variational penalty. `diagnostics.effective_counts` contains the
frequency-weighted column sums of the returned responsibilities.

The exported Gaussian density uses normalized empirical component masses
and the inverse expected precision of each component. The optimizer uses
expected log weights and expected log likelihoods. Those different formulas
can give different probabilities for the same row. The low-level
`GaussWish` and `NormGamma` interfaces expose `inverse_expected_precision()`,
`expected_covariance()` and `predictive_covariance()` separately. The last
two require the corresponding moments to exist. The density exported by
`fit_vdp` is a Gaussian approximation.

`GaussianMixture::save` writes a versioned, locale-independent text density.
`load` validates its parameters. Keep preprocessing, options, data version,
code revision, diagnostics and training assignments separately if you need
to reproduce or restart a fit. Component indices are local to one fit.
Compare independent partitions with label alignment or permutation-invariant
quantities such as the full mixture moments.

## Diagonal models

`fit_dgmm` and `GaussianMixture::create_diagonal(weights, means, variances)`
keep K by D variances. Use `is_diagonal()` to check the representation.
`diagonal_variances()` returns an empty matrix for a full model, including
a full model whose off-diagonal entries happen to be zero.

Setup and storage take O(KD). Scoring N point observations takes O(NKD).
Conditioning updates the weights using only the observed coordinates and
retains the means and variances of the remaining coordinates. With supplied
observation covariances, the expected score uses only their diagonal entries.
Validation still checks the full input covariance matrices.

- `mean()` reads the cached mixture mean without allocating a matrix.
- `moments()` requests a full D by D mixture covariance. Differences among
  component means can induce correlations even with independent features
  inside each component.
- `covariances()` requests K dense D by D component matrices.

These two dense results are computed independently on first access, cached
and safe to read concurrently. Only request them when the output fits in
memory. The first call can throw on allocation failure.

The compact text header is `VCTK_DGMM 1 K D`. Each row contains one weight,
D means and D variances. `load` continues to read `VCTK_GMM 1 K D` full
models. For an older reader, construct a full model with
`GaussianMixture::create(model.weights(), model.means(), model.covariances())`
and save that result. Rebuild C++ clients after the model layout change.

## Limits, convergence and failures

- `FitOptions::max_iterations` defaults to 300 per main VBEM run. Set it
  to `-1` for an unlimited fit. Split budgets default to 15 local iterations
  and one full-data evaluation. A repeated split and prune cycle has a
  separate guard.
- Inspect `diagnostics.converged`. A capped final fit can return a usable
  model with this flag clear. `iterations` includes proposal work.
  `record_history` stores the main objectives before finalization. Use
  `pass` and `components` to distinguish changes of model size.
- `max_components` limits growth. `pruning_cutoff` is a minimum effective
  mass. Removing all support or leaving a row with zero retained mass
  reports `PruneFailure`. Increase `min_split_improvement` to require a
  larger relative gain.
- Check a `Result` before dereferencing it. Invalid inputs, numerical
  failures and I/O errors carry a category and diagnostic message. Ordinary
  allocation failures can still throw.
- An exponential rate must be finite and positive. An unrepresentable
  posterior rate fails the fit, including when both factors are finite.

## Execution and reproducibility

OpenMP is optional and disabled by default. In an enabled build with
`n_threads = 0`, the solver stays serial for one component or fewer than
32,768 input scalars in a batch. Larger batches can use up to the smaller of
the component count and the OpenMP runtime limit. A positive worker setting
overrides the size threshold. `diagnostics.peak_threads` records the largest
team observed. Worker exceptions are collected and reported after joining.

Use `Execution::serial` for a serial experiment or when parallelizing over
independent fits in the caller. Keep the inputs and options unchanged until
the call returns. Concurrent reads of one immutable
Gaussian model are supported. Synchronize writes to an online accumulator.
Record compiler, Eigen version and execution settings. Expect small
floating-point differences across builds, especially near a split threshold.

## Orienting full Gaussian splits

The default principal-axis sign uses a seed tied to column position.
Permuting features can exchange the two children. In VDP one child keeps
the existing stick and the other receives the new stick, so this exchange
can change later split decisions and cluster membership.

For experiments that permute features, select the following C++ policy.

```cpp
vctk::FitOptions options;
options.arithmetic = vctk::Arithmetic::stable_projected;
auto result = vctk::fit_vdp(observations, options);
```

For each trial, project the candidate rows about the posterior mean onto
the leading axis. The row with the largest absolute projection anchors
the first child. Exact ties use the first such row. Zero projections join
that child. This rule applies to the initial partition before local
refinement. It preserves the input units and the stable covariance and
weight updates. Both posterior policies work with VDP and BGMM.
DGMM and BEMM reject this setting.

Keep row order fixed. A repeated leading eigenvalue can change the axis
itself, and roundoff can affect close ties or acceptance thresholds.
This policy does not guarantee bitwise agreement across permutations.
Record the policy with the experiment since it can change the fitted
model even in the original feature order.

## Replaying serial VDP fits

Version 0.3.1 exposes the arithmetic used by the archived serial Gaussian
learner. Rebuild C++ consumers after updating the package. To select it,
start with the controls and observation order from the original experiment.

```cpp
vctk::FitOptions options;
options.execution = vctk::Execution::serial;
options.arithmetic = vctk::Arithmetic::historical_vdp;
auto result = vctk::fit_vdp(observations, options);
```

This policy requires dense, exact, unweighted observations. It uses raw
second moments, a pivoted LDLT solve, the original power iteration seed,
prefix subtraction for stick masses and log-domain row normalization.
Posterior reporting remains independent. A snapshot callback observes
the terminal E step of a consistent search.

Use the default `Arithmetic::stable` for new studies. Raw moments can lose
within-cluster variance at large coordinate offsets. The original split
seed can miss a principal direction. The historical source uses Clang
expression-level contraction to reproduce the reference build. Exact
agreement depends on the compiler, architecture and Eigen configuration.
The regression fixture checks a warm-started E step and its preceding
posterior against the serial b5ad7dd kernels.

## Migrating to 0.3

Use `#include <vctk/vctk.hpp>` and `find_package(vctk 0.3 CONFIG REQUIRED)`.
Install to a fresh prefix so headers from an earlier installation cannot
mask a missed migration. Rebuild all C++ clients with C++23.

| Removed C++ interface | Replacement |
| --- | --- |
| `learnVDP` | `fit_vdp(x, options)` |
| `learnVDPUncertain` | `fit_vdp(x, options, {.covariances = cov})` |
| `learnBGMM`, `learnDGMM`, `learnBEMM` | `fit_bgmm`, `fit_dgmm`, `fit_bemm` |
| `VbemOptions` and the `VdpOptions` alias | `FitOptions` |
| Separate prior argument | `prior_width` |
| `max_vbem_iters`, `max_clusters` | `max_iterations`, `max_components` |
| `converge`, `prune_zero_cutoff` | `tolerance`, `pruning_cutoff` |
| `deterministic = true` | `execution = Execution::serial` |
| `LearnProgress` | `FitProgress` |
| Output assignments and free energy | `fit->responsibilities` and `fit->diagnostics.objective` |
| Gaussian component means and inverse expected precisions | `fit->model.means()` and `fit->model.covariances()` |
| Weight counts and expected log weights | `diagnostics.effective_counts` and `diagnostics.expected_log_weights` |
| Component mass from `getN()` | `diagnostics.parameter_counts` |
| Fit exceptions | Check `fit.error().code`, `.message` and optional `.context` on failure |

To reproduce the old defaults, explicitly set `max_iterations = -1` and
`posterior_policy = PosteriorPolicy::terminal`. The unused `random_seed`
setting has been removed. The solver uses a deterministic split direction.

### Reporting and observers

- **Consistent** fits prune using assignment mass and refit on retained
  support. The two count vectors agree with the weighted column sums of the
  returned assignments. With sparse updates, `zero_cutoff` selects active
  components during the search and `pruning_cutoff` governs retention. Every
  retained component participates in finalization.
- **Terminal** fits prune using component mass and retain the last M-step
  parameters and the objective before pruning. After pruning the assignment
  rows are renormalized and the weight counts are updated. Component counts
  can differ from weight counts. Even without pruning, the last E step can
  change assignments relative to the M step.
- **Snapshots** expose the terminal E step of a dense, consistent
  `fit_vdp` or `fit_bgmm` search. The callback receives both assignment
  matrices, parameter masses, means, covariances and objective before
  finalization. Copy data you need after the callback returns. No extra
  assignment buffer is needed when the callback is unset.

`progress_callback` runs once per outer pass, starting at zero. The
posterior callback runs after the last progress event. At that point
`ErrorContext::outer_iteration` counts completed passes. Throwing from
either callback aborts the fit with `ErrorCode::CallbackFailure`. The
optional `error_callback` receives the failure context. Exceptions from
that observer are ignored. A failed fit publishes no partial result.

An empty covariance span denotes point observations. Otherwise pass one
finite symmetric positive-semidefinite covariance per row. The fitter
validates them once with LDLT and keeps them aligned through split
refinement. Direct `GaussWish` vector calls retain their strict eigenvalue
check, which may reject a tiny negative computed eigenvalue at the
semidefinite boundary.

### C and batch merging

The C ABI retains terminal reporting and an unlimited default budget.
Initialize with `vctk_default_options()`, pass row-major doubles and label
storage to `vctk_learn_vdp_labels`, and check the status before reading
outputs. The optional message buffer receives a bounded diagnostic.

Include `<merge.hpp>` for
`vctk::merge::mergeMixtureModel(x, prior, *fit, alpha, truncation)`.
The merge uses the fitted component masses. Its threshold is heuristic
and component order matters. Use [streaming statistics](online.md) for
explicit decay, windows and persistent identities.
