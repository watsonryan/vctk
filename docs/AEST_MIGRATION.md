<!--
@file AEST_MIGRATION.md
@brief Migrate the AEST VCTK adapter and reproduce its ICE and BCE fits.
@author Watson
-->

# AEST migration to VCTK 0.3

AEST's pin at `ab47f5d` uses the removed C++ output-parameter API. Update
the pin and the adapter together. AEST can keep its existing public learner,
sample IDs, schemas and covariance convention.

## 1. Update the package and source lock

- Pin the same full VCTK commit in `cmake/dependencies.json` and
  `tools/provision_vctk.py`. Set the VCTK package version to `0.3.0`.
- Request `vctk 0.3 CONFIG` in `CMakeLists.txt`, `cmake/aestConfig.cmake.in`
  and the provisioning script's installed-consumer probe. Link
  `vctk::vctk` and use C++23 throughout. Start with a clean install prefix.
- VCTK's own CMake project supports an offline build with installed Eigen.
  Select `VCTK_DEPENDENCIES=SYSTEM` and disable examples, tests, benchmarks
  and Python. The core needs no fmt or spdlog. If retaining the AEST offline
  wrapper, update its project and package version, require `cxx_std_23`,
  and include all library sources. Keep the dependency manifest, build
  receipts, license notices and CI checks consistent with the chosen build.
- Change the compiled capability test to call `fit_vdp` with nonzero
  observation covariances and a snapshot callback. Check normalized rows,
  matching parameter-assignment dimensions, effective counts and a finite
  objective. A working example is in VCTK's `test/consumer/client.cpp`.

## 2. Preserve the three reporting paths

Include `<vctk/vctk.hpp>` in `adapters/vctk/learner.cpp`. Use
`vctk::FitOptions` with `execution = vctk::Execution::serial`. Copy
`max_iterations`, `max_components`, `prior_width` and `tolerance` from the
AEST learning options. Pass an empty covariance span for exact observations.

| AEST control | VCTK field |
| --- | --- |
| `free_energy_tolerance` | `fenergy_delta` |
| `sparse_update_cutoff` | `zero_cutoff` |
| `pruning_cutoff` | `pruning_cutoff` |
| `split_improvement_tolerance` | `min_split_improvement` |
| `split_refinement_iterations` | `split_refine_iters` |
| `split_evaluation_iterations` | `split_evaluate_iters` |

| AEST path | VCTK policy | State to export |
| --- | --- | --- |
| `consistent_final` | `consistent` | Returned assignments, model and diagnostics |
| ICE `terminal_parameter_update` | `consistent` with `posterior_callback` | Snapshot immediately before finalization |
| `fit_historical_bce` | `terminal` without a snapshot | Returned assignments and last M-step components |

**ICE needs the consistent search.** The terminal policy changes the pruning
criterion. Selecting it for ICE can change the retained components. Keep
`sparse = false` for snapshots. Preserve the original ICE controls, including
the float-derived tolerances, unit prior, unlimited iteration and component
budgets, 16 refinement iterations and two full-data evaluation iterations.

The following fragment assumes `settings` contains the mapped controls and
`batch` is a validated AEST learning batch. Use it for the two adapter stages.

```cpp
std::optional<vctk::PosteriorSnapshot> snapshot;
settings.posterior_policy = vctk::PosteriorPolicy::consistent;
if (stage == VctkPosteriorStage::terminal_parameter_update) {
  settings.posterior_callback = [&](const vctk::PosteriorSnapshot& s) {
    snapshot = s;
  };
}
auto fit = vctk::fit_vdp(batch.values, settings,
                         {.covariances = batch.uncertainty});
if (!fit) {
  const auto& error = fit.error();
  return fail(error.code == vctk::ErrorCode::InvalidArgument
                  ? ErrorCode::invalid_argument
                  : ErrorCode::numerical_failure,
              error.message);
}
```

For ICE use the snapshot's `responsibilities` for categorical assignments,
`parameter_responsibilities` for the preceding M step, and its
`effective_counts`, `means`, `covariances` and `objective` together.
Check that the snapshot arrived. For the consistent stage both assignment
matrices come from `fit->responsibilities`. Use `fit->diagnostics.parameter_counts`,
`fit->diagnostics.objective`, `fit->model.means().row(k).transpose()` and
`fit->model.covariances()[k]`. Both paths report inverse expected precision.
AEST's empirical mixture weights are the column means of the returned
categorical assignments.

Historical BCE accepts exact observations only. Use the original controls
with `posterior_policy = vctk::PosteriorPolicy::terminal` and call
`fit_vdp(batch.values, settings)`. Retain the returned component parameters
even if pruning changed the assignments.

## 3. Verify the adapter

Migrate direct calls in `tests/test_vctk.cpp` as well. The progress event
is `vctk::FitProgress`. Compare `diagnostics.expected_log_weights`,
`effective_counts` and `parameter_counts` separately. Reconstruct a reference
posterior from the input assignments where needed for independent objective
checks. Low-level tests can include `<distributions.hpp>` explicitly.

These commands assume sibling checkouts, a common Eigen installation,
Python and Ninja. Run from the VCTK root after updating AEST. Set
`Eigen3_DIR` to the directory containing `Eigen3Config.cmake`.

```sh
cmake -S . -B build/aest-vctk -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DVCTK_DEPENDENCIES=SYSTEM -DEigen3_DIR="$Eigen3_DIR" \
  -DVCTK_BUILD_TESTS=OFF -DVCTK_USE_OPENMP=OFF
cmake --build build/aest-vctk --parallel 4
cmake --install build/aest-vctk --prefix "$PWD/build/aest-prefix-0.3"
cmake -S ../aest -B build/aest-adapter -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DAEST_BUILD_NUMERICS=ON -DAEST_WITH_VCTK=ON -DAEST_BUILD_EXAMPLES=ON \
  -DEigen3_DIR="$Eigen3_DIR" -Dvctk_DIR="$PWD/build/aest-prefix-0.3/lib/cmake/vctk"
cmake --build build/aest-adapter --target test_vctk aest_replay_noise aest_check_bce_fit
ctest --test-dir build/aest-adapter -R '^aest\.(vctk|frozen_noise_replay)$' --no-tests=error --output-on-failure
```

Check that both tests ran. With the historical BCE inputs available, run
the six fixed-input learner refits.

```sh
python3 -B ../aest/experiments/legacy_regression.py build/aest-adapter \
  ../aest/artifacts/integration build/aest-adapter --artifacts ../aest/artifacts --groups learner
```

The reference comparison covers 600,828 assignments. Require zero changed
labels and maximum absolute differences of at most 1e-7 m for means and
1e-6 m² for covariances. See the [fit guide](PRODUCTION.md) for solver
defaults and the full option mapping.
