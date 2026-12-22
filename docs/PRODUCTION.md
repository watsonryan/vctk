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
| `include/vctk.hpp`, `include/vctk_c.h` and `adapters/python/` | Adapt the solver to existing C++ outputs, C status codes and Python exceptions. |

Keep measurement definitions, feature transforms, coordinate frames and
selection policies in the application. AEST can pass conditional moments
directly. Linking the numerical library requires no logging, plotting or
argument-parsing framework.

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

Value-returning learners use `PosteriorPolicy::consistent`. After pruning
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

- `FitOptions::max_iterations` defaults to 300 per main VBEM run. The
  legacy `VbemOptions::max_vbem_iters` and `vctk_default_options()` default
  to `-1`, which removes this cap. Split budgets default to 15 local iterations and one
  full-data evaluation. A repeated split and prune cycle has a separate
  guard.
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
independent fits in the caller. Keep each call's inputs unchanged and give
each legacy call separate output objects. Concurrent reads of one immutable
Gaussian model are supported. Synchronize writes to an online accumulator.
Record compiler, Eigen version and execution settings. Expect small
floating-point differences across builds, especially near a split threshold.

## Migration from 0.1

Rebuild C++ consumers with C++23. The option and mixture types gained
members. Existing `learnVDP`, `learnBGMM`, `learnDGMM` and `learnBEMM`
calls retain the default `terminal` reporting policy. Parameters reflect
the last M step, surviving assignments are renormalized after pruning, and
the reported energy precedes terminal pruning. Parameter counts can differ
from final assignment counts. For the historical BCE schedule set
`split_refine_iters = 16` and `split_evaluate_iters = 2`.

For consistent reporting set `VbemOptions::posterior_policy` to
`PosteriorPolicy::consistent`. During a sparse search, `zero_cutoff` controls
activation and `prune_zero_cutoff` controls retention. Consistent finalization
refits every retained component using its returned assignment mass, including
components that just fell below the activation threshold.

`learnVDPUncertain` and the Gaussian vector overloads require one covariance
per row. They retain the feature branch's strict eigenvalue check. Any
negative computed eigenvalue, including roundoff at zero, rejects the input.
The value API uses an LDLT factorization and accepts an empty covariance
span for point observations. Both validate before fitting. Split refinement
uses the same row indices for the means and covariances.

An optional `posterior_callback` on dense consistent full Gaussian fits
receives the final E-step assignments, the assignments behind the parameters,
counts, means, covariances and objective immediately before finalization.
A snapshot is valid for the duration of the callback.

The legacy C++ calls throw `std::invalid_argument` for invalid input and
`vctk::RuntimeError` with a code and context for solver failures. Outputs
are committed only after success. `progress_callback` runs after each
outer pass. Its pass index starts at zero. Errors during the posterior
callback or finalization report the number of completed passes.
An observer can interrupt the fit by throwing. The
`error_callback` is best effort and its exceptions are ignored.

C clients can initialize the unchanged options layout with
`vctk_default_options()`. Pass row-major doubles, label storage and a valid
option pointer to `vctk_learn_vdp_labels`. Check the status before reading
outputs. The optional message buffer receives a bounded diagnostic.

Corrected split directions, diagonal variances and retained merge counts can
change outputs from historical builds. `mergeMixtureModel` greedily pools
matched components. Its threshold is heuristic and its order matters.
Use [streaming statistics](online.md) for explicit decay, windows and
persistent identities.

## AEST integration

This branch includes `feature/uncertain-observations` at `ab47f5d`, the
VCTK revision pinned by AEST. To test a local install, point AEST at the
exported CMake package. Use the same Eigen installation and C++23 toolchain
for both builds. These commands assume the two repositories are siblings and
the VCTK installation uses `lib`.

```sh
cmake --install build/macos-release --prefix "$PWD/build/install"
cmake -S ../aest -B build/aest-adapter -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAEST_BUILD_NUMERICS=ON -DAEST_WITH_VCTK=ON -DAEST_BUILD_EXAMPLES=ON \
  -Dvctk_DIR="$PWD/build/install/lib/cmake/vctk"
cmake --build build/aest-adapter --target test_vctk aest_replay_noise aest_check_bce_fit
ctest --test-dir build/aest-adapter -R '^aest\.(vctk|frozen_noise_replay)$' --output-on-failure --no-tests=error
```

For Homebrew OpenMP builds set `OpenMP_ROOT` for the consumer if necessary.
Python enables the frozen noise replay test. With AEST's historical BCE
inputs in `../aest/artifacts/bce-probe-v1/3_lq`, run its six learner refits
and write the comparison report under the build directory.

```sh
python3 -B ../aest/experiments/legacy_regression.py build/aest-adapter \
  ../aest/artifacts/integration build/aest-adapter --artifacts ../aest/artifacts --groups learner
```

The AEST offline provisioning wrapper inspected on 2026-12-21 pins its own
source revision and compiles it as C++20. Updating that workflow to VCTK
0.2 requires C++23 and a revision containing these changes. The installed
package already propagates the language requirement.
