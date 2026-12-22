<!--
@file performance.md
@brief Reproduce VDP thread sweeps and diagonal Gaussian scaling measurements.
@author Watson
-->

# VCTK performance and validation

## Reproduce a thread sweep

Use a Release build. Set `VCTK_USE_OPENMP=ON` or use the OpenMP preset.
The example assumes a locally installed OpenMP runtime. Use `linux-openmp`
in place of `macos-openmp` on Linux.

```sh
cmake --preset macos-openmp -DVCTK_DEPENDENCIES=FETCH -DVCTK_BUILD_BENCHMARKS=ON
cmake --build --preset build-macos-openmp --target vctk_bench_vdp --parallel 4
build/macos-openmp/vctk_bench_vdp --n 1000 --d 2 --k 3 --seed 42 \
  --threads 0,1,2,4,8 --reps 5 --warmup 1 --csv build/bench/small.csv
build/macos-openmp/vctk_bench_vdp --n 20000 --d 10 --k 10 --seed 42 \
  --threads 0,1,2,4,8 --reps 5 --warmup 1 --csv build/bench/large.csv
```

The driver generates the dataset once, warms up each worker setting and
interleaves repetitions. The measured interval covers `fit_vdp` through
construction of the model and diagnostics. Scoring, assignment checks and
file I/O happen afterward. Compare rows with the same seed, shape and
solver controls. Record the standard library as well as the seed when
comparing systems because normal variate generators can differ.

## Measurements from 2026-12-21

These timings predate the December 22 integration of `ab47f5d`, including
the restored probability checks after each E step.

Apple M4, macOS arm64, AppleClang 17, Eigen 3.4.0, Release `-O3` with
OpenMP. Other processes were active and system load varied substantially.
These synthetic measurements describe this machine and these workloads.
Use a quiet host and representative data for release thresholds.

### Same driver on both versions

The [raw comparison](measurements/legacy.csv) uses the benchmark source
from `e7bc85e` compiled separately against each version of the library and
its own headers. Both use the legacy `learnVDP` call, terminal reporting,
one worker, seed 42, a 24-component limit, 150 main iterations and 20 local
refinement iterations. The baseline uses C++20 and its original compiler
settings. The working tree uses C++23 with `-fno-fast-math -ffp-contract=off`.

Six pairs of processes alternated which version ran first. Each process
measured ten small fits or one large fit. All samples including the first
were retained. Times below are medians across individual fits.

| Rows × features | Generating groups | Fits per version | e7bc85e | Updated | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,000 × 2 | 3 | 60 | 3.870 ms | 2.312 ms | 1.67× |
| 20,000 × 10 | 10 | 6 | 7,849 ms | 1,696 ms | 4.63× |

The large baseline samples ranged from 6.13 to 10.35 seconds. Updated
samples ranged from 1.47 to 1.86 seconds. Both versions found 3 and 10
clusters and printed the same objectives at the original driver's precision
(3726.08 and 311677). That precision cannot establish numerical equivalence.
Use the analytical and regression tests to check the underlying calculations.

### Current value API

The current driver includes consistent posterior finalization and model
construction. Compare worker settings within this table. Each cell reports
median milliseconds over five measured fits. The links provide per-fit
settings, work counters, quality checks and timings.

| Input | Auto | 1 | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [1,000 × 2](measurements/fit-1000.csv) | 2.31 | 2.48 | 3.69 | 3.42 | 3.91 |
| [20,000 × 10](measurements/fit-20000.csv) | 492.27 | 1,219.31 | 788.60 | 584.39 | 464.15 |

All 50 fits converged. For each input, all worker settings had identical
reported objectives, training log densities, iterations and component counts.
The largest absolute discrepancy in an assignment row sum was 1.12e-16
or less. Automatic scheduling peaked at one worker on the small case and
ten on the large one. The `threads` column gives the requested limit and
`peak_threads` includes work on tentative components.

## What changed in the solver

- Each component caches Cholesky factors and distribution terms between
  parameter updates. Centered scatter and distance calculations use blocks.
- The E step uses the assignment matrix for log scores, subtracts the row
  maximum and exponentiates each score once. The split ranking reuses these
  normalizers on unchanged support.
- Work buffers persist between iterations. Split refinement gathers only the
  selected rows and their associated weights and uncertainties.
- Automatic scheduling bypasses OpenMP for small workloads. The largest
  possible team is bounded by the number of components being evaluated.

The dense assignment matrix still costs O(NK) doubles. A trial split needs
a separate candidate partition. Full Gaussian sufficient statistics require
O(KD²) storage, and per-row observation covariances add O(ND²) input storage.
Profile these costs on the intended research workload before adding further
parallel backends.

## Diagonal Gaussian scaling

Build the DGMM driver in the same Release configuration.

```sh
cmake --build --preset build-macos-openmp --target vctk_bench_dgmm
build/macos-openmp/vctk_bench_dgmm
```

This benchmark isolates the expense of returning and scoring a model. It
uses 64 deterministic observations, four seeded components, one main VBEM
iteration and serial execution. The iteration limit keeps optimization work
fixed. Do not interpret the measurements as time to convergence. Serialization
runs outside the timed regions.

The [paired measurements](measurements/dgmm.csv) compare the same driver
compiled against two working-tree builds. The earlier `fit_dgmm` expanded
variances into full covariance matrices. The compact version preserves one
variance per feature per component. The two executables ran in alternating
order over four pairs on the Apple M4 with Eigen 3.4.0 and AppleClang 17.
Each process reported the median of five repetitions after one warmup.
The table gives the median of those process results in milliseconds.

| Features | Dense fit | Compact fit | Dense score | Compact score | Dense bytes | Compact bytes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 128 | 0.860 | 0.075 | 0.365 | 0.014 | 150,407 | 20,360 |
| 512 | 69.928 | 0.375 | 8.664 | 0.068 | 2,174,381 | 81,326 |
| 1,024 | 517.381 | 0.915 | 48.975 | 0.161 | 8,543,034 | 162,619 |

The mean log densities matched at round-trip precision for every pair
and shape. Bytes measure the serialized text, excluding optimizer state.
System load varied, including concurrent compilation. The size reduction
is reproducible from the file format. Timings depend on hardware, data
and the number of iterations in the actual fit.
