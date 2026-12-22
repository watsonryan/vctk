<!--
@file README.md
@brief Build VCTK, choose a learner and use a fitted model.
@author Watson
-->

# VCTK

VCTK is a C++23 library for variational Bayesian clustering. Fit a mixture to
observations, inspect convergence, then reuse a compact model to score or
condition new data. Input matrices hold one observation per row and one
feature per column. The library uses double precision.

## First fit

```cpp
#include <vctk/vctk.hpp>
#include <iostream>

int main() {
  Eigen::MatrixXd x(80, 1);
  for (int i = 0; i < 80; ++i)
    x(i, 0) = (i < 40 ? -4. : 4.) + .1 * (i % 5 - 2);
  vctk::FitOptions options;
  options.max_components = 3;
  auto fit = vctk::fit_vdp(x, options);
  if (!fit) {
    std::cerr << fit.error().message << '\n';
    return 1;
  }
  if (!fit->diagnostics.converged) return 2;
  std::cout << fit->model.means() << '\n';
  std::cout << fit->diagnostics.effective_counts.transpose() << '\n';
}
```

The [research example](examples/research_example.cpp) adds per-observation
uncertainty, evaluates held-out log density, saves and reloads the model and
computes the conditional mean and variance of one feature given another.

## Choose a learner

| Entry point | Component model | Weights | Observation domain |
| --- | --- | --- | --- |
| `fit_vdp` | Full Gaussian | Stick-breaking | Finite real |
| `fit_bgmm` | Full Gaussian | Dirichlet | Finite real |
| `fit_dgmm` | Diagonal Gaussian | Dirichlet | Finite real |
| `fit_bemm` | Independent exponential | Dirichlet | Finite nonnegative |

All four return `vctk::Result<T>`, an alias for `std::expected<T, vctk::Error>`.
The result owns the model, N by K training responsibilities and diagnostics.
The fitted component count K can be smaller than `max_components`.
The Gaussian model supports prediction, log density, conditioning, moments
and versioned text I/O. The exponential result exposes weights and rates.

`fit_dgmm` keeps one variance per component and feature. Use
`model.diagonal_variances()` and `model.mean()` for compact queries.
Calling `covariances()` or `moments()` explicitly requests dense output.
The [operations guide](docs/PRODUCTION.md) covers storage costs and the
compact file format under “Diagonal models.”

`FitInputs` accepts positive frequency weights and initial responsibilities.
Full Gaussian fits also accept one conditional feature covariance per row.
Each covariance follows its row through split refinement and contributes to
both the sufficient scatter and the expected log likelihood.

All four learners use `FitOptions`. The default `PosteriorPolicy::consistent`
refits parameters and recomputes the objective at the returned assignments.
Choose `PosteriorPolicy::terminal` to retain the last parameter update and
pre-pruning objective. Dense, consistent full Gaussian fits can inspect both
assignment matrices before the final refit with `posterior_callback`.

Use `fit->responsibilities` to analyze the variational training partition.
Use `fit->model.responsibilities(x)` to apply the fitted Gaussian density.
The [operations guide](docs/PRODUCTION.md) explains why these can differ.

## Build and test

Use CMake 3.25 or newer, a C++23 compiler and standard library with
`std::expected`, and Eigen 3.4 or newer. Presets use Ninja. The default
configuration looks for locally installed packages. This example fetches
pinned sources for Eigen and the example dependencies.

```sh
cmake --preset macos-release -DVCTK_DEPENDENCIES=FETCH -DVCTK_BUILD_EXAMPLES=ON
cmake --build --preset build-macos-release --parallel 4
ctest --preset test-macos-release --output-on-failure
./build/macos-release/vctk_research_example
```

On Linux substitute `linux-release` throughout. Both platforms provide
`debug`, `release`, `openmp` and `sanitize` variants. The OpenMP presets
require a C++ OpenMP runtime. The sanitizer presets enable ASan and UBSan.
See `cmake --list-presets` for the choices on this host.

To reproduce the Ubuntu 24.04 sanitizer job with Clang 18 and libc++,
keep the environment below for both configuration and the installed
consumer test. Clang's `-static-libstdc++` flag links the selected libc++
runtime statically. This avoids an allocation mismatch in the shared
exception runtime while keeping ASan's allocation checks enabled.

```sh
export CC=clang-18 CXX=clang++-18
export CXXFLAGS=-stdlib=libc++ LDFLAGS=-static-libstdc++
cmake --fresh --preset linux-sanitize -DVCTK_DEPENDENCIES=SYSTEM
cmake --build --preset build-linux-sanitize --parallel 2
ctest --preset test-linux-sanitize --no-tests=error
```

| Configure option | Effect |
| --- | --- |
| `VCTK_DEPENDENCIES=SYSTEM` | Find installed packages. Default. |
| `VCTK_DEPENDENCIES=FETCH` | Fetch pinned source revisions on first configure. |
| `VCTK_DEPENDENCY_DIR=/path/to/deps` | Use an offline tree with `eigen3-src` and relevant `fmt-src`, `spdlog-src` and `cli11-src` directories. |
| `VCTK_USE_OPENMP=ON` | Enable bounded component parallelism. Off by default. |
| `VCTK_BUILD_EXAMPLES=ON` | Build research and merge examples. The CSV examples use fmt and spdlog. |
| `VCTK_BUILD_BENCHMARKS=ON` | Build the VDP thread sweep and DGMM scaling benchmark. The VDP tool uses CLI11, fmt and spdlog. |
| `VCTK_BUILD_PYTHON=ON` | Build the optional NumPy extension with pybind11. |
| `VCTK_BUILD_DOCS=ON` | Add the `vctk_docs` target. Build it to generate `doxygen/html/index.html` in the build directory. |

## Install and consume

Version 0.3 removes the output-parameter C++ learners and the top-level
`<vctk.hpp>` header. Rebuild against a fresh prefix using `<vctk/vctk.hpp>`.
See the [migration guide](docs/PRODUCTION.md) for the new API and defaults.

```sh
cmake --install build/macos-release --prefix "$PWD/build/install-0.3"
```

In a consuming CMake project with C++ enabled, add the installation prefix to
`CMAKE_PREFIX_PATH` and link the exported target.

```cmake
find_package(vctk 0.3 CONFIG REQUIRED)
target_link_libraries(my_experiment PRIVATE vctk::vctk)
```

The static archive uses Eigen and, when enabled, OpenMP. The consuming
project must provide compatible dependencies. For an offline Eigen checkout
pass `-DEigen3_SOURCE_DIR=/path/to/eigen3-src`. The package tests install to a
fresh prefix, move it, then build separate C and C++ clients.

## Research workflows

- [Fit conventions and migration](docs/PRODUCTION.md) cover posterior reporting, uncertainty, callbacks and the C interface.
- [Streaming updates](docs/online.md) cover stable component IDs, forgetting and sliding windows.
- [Python and NumPy](docs/python.md) cover fitting, prediction and model interchange.
- [Performance measurements](docs/performance.md) cover timing, thread selection and numerical checks.

For a two-batch merge run the following commands from the repository root
after building the examples. The plot script requires Matplotlib.

```sh
./build/macos-release/vctk_merge_proof_example
./build/macos-release/vctk_vdp_example
python3 examples/plot_vdp.py --points build/examples/vdp_points.csv \
  --centers build/examples/vdp_merged_centers.csv --out build/examples/vdp_plot.pdf
```
