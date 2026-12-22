<!--
@file python.md
@brief Build the NumPy extension, fit observations and reuse Gaussian mixtures.
@author Watson
-->

# Python interface

Use `vctk` from Python to fit a full-covariance variational Dirichlet process
mixture or a finite diagonal Gaussian mixture, inspect convergence and
apply the fitted model to new data. The
extension links the same C++23 archive that native callers use. Python is
optional and disabled by default.

## Build and test

Start from the repository root with CMake 3.25 or newer, a C++23 toolchain
with `std::expected`, Eigen 3.4 or newer and a Python 3.9+ interpreter with
development headers. Install NumPy and pybind11 into the selected environment.
Skip the first three commands when those packages are already available.

```sh
python3 -m venv build/python-env
. build/python-env/bin/activate
python -m pip install numpy "pybind11>=2.12"
cmake -S . -B build/python-release -DCMAKE_BUILD_TYPE=Release \
  -DVCTK_BUILD_PYTHON=ON -DPython_EXECUTABLE="$(command -v python)"
cmake --build build/python-release --parallel 2
ctest --test-dir build/python-release -R 'python_sanity|installed_consumer' --output-on-failure
export PYTHONPATH="$PWD/build/python-release/python${PYTHONPATH:+:$PYTHONPATH}"
```

The configuration looks for pybind11 in the chosen Python environment and
in system CMake packages. Set `-Dpybind11_DIR=/path/to/share/cmake/pybind11`
to select a separate installation. pybind11 2.11 works with NumPy 1.x.
Use pybind11 2.12 or newer with NumPy 2.x. The native dependency options
also apply here. CMake uses local packages unless you request a download.

To install only the extension into an activated virtual environment on
Linux or macOS, run the following command. Set `-DCMAKE_INSTALL_LIBDIR=lib`
during configuration on distributions that default to a separate `lib64`.

```sh
cmake --install build/python-release --component python --prefix "$VIRTUAL_ENV"
```

The installed file goes under `lib/pythonX.Y/site-packages` for the selected
interpreter. A full installation includes the archive, public headers and CMake
package as well. The CTest consumer test moves the installation to a different
directory and imports the extension from there.

## Fit and predict

Each row holds one observation. Each column holds one feature. Arrays in
either memory order work. Fortran-contiguous `float64` matrices allow Eigen
to read the sample matrix directly. Leave inputs unchanged while native
calls run, since fitting and numerical queries release the Python interpreter
lock.

```python
import numpy as np
import vctk

rng = np.random.default_rng(42)
x = np.asfortranarray(np.vstack([
    rng.normal([-3., -1.], 0.3, (100, 2)),
    rng.normal([ 3.,  1.], 0.3, (100, 2)),
]))
options = vctk.FitOptions()
options.max_components = 4
options.max_iterations = 100
options.execution = vctk.Execution.serial
options.record_history = True

fit = vctk.fit_vdp(x, options)
np.testing.assert_allclose(fit.responsibilities.sum(axis=1), 1.)
print(fit.diagnostics.converged, fit.diagnostics.effective_counts)
print(fit.objective, fit.diagnostics.iterations)
print(fit.model.predict(x[:5]))
print(fit.model.score(x[:5]))

text = fit.model.dumps()
model = vctk.GaussianMixture.loads(text)
conditional = model.conditional([0], np.array([3.]))
print(conditional.mean, conditional.covariance)
```

`fit.responsibilities` contains the N by K variational assignments used for
training. `fit.objective` is their final variational free energy. Inspect
`fit.diagnostics.converged` before comparing runs that might have reached an
iteration cap. With `record_history` enabled each entry in
`fit.diagnostics.history` records the model selection pass, component count
and objective before finalization. For automatic scheduling set
`options.execution = vctk.Execution.automatic` and optionally set
`options.n_threads` to a positive upper bound. OpenMP requires a build with
`-DVCTK_USE_OPENMP=ON`.

## Frequencies, uncertainty and warm starts

Both learners accept `weights` and `initial` as optional keyword arguments.
Only `fit_vdp` accepts per-observation `covariances`.

| Argument | Shape | Meaning |
| --- | --- | --- |
| `weights` | N | Positive frequency weights. A weight of two counts an observation twice. |
| `covariances` | N by D by D | Conditional feature covariances in the same coordinates as the observation means. Each matrix must be finite, symmetric and positive semidefinite. |
| `initial` | N by K | Initial responsibilities in the same row order. Values must be nonnegative and each row must sum to one. |

```python
frequencies = np.ones(len(x))
frequencies[:10] = 2.
within = np.repeat((0.01 * np.eye(2))[None, :, :], len(x), axis=0)
refit = vctk.fit_vdp(x, options, weights=frequencies, covariances=within,
                     initial=fit.responsibilities)
np.testing.assert_allclose(refit.diagnostics.effective_counts.sum(), frequencies.sum())
```

## Diagonal Gaussian mixtures

Use `fit_dgmm` when features are independent within each component. It
returns the same `FitResult` as `fit_vdp`. Component variances take K by D
storage. To build a model directly, pass one strictly positive variance
per component and feature to `GaussianMixture.create_diagonal`.

```python
diagonal = vctk.fit_dgmm(x, options, weights=frequencies,
                         initial=fit.responsibilities)
compact = diagonal.model
assert compact.is_diagonal
assert compact.diagonal_variances.shape == (len(compact), x.shape[1])
rebuilt = vctk.GaussianMixture.create_diagonal(
    compact.weights, compact.means, compact.diagonal_variances
)
np.testing.assert_allclose(rebuilt.log_density(x), compact.log_density(x))
```

`model.mean` reads the mixture mean directly. Requesting
`model.covariances` materializes K dense D by D matrices. Requesting
`model.covariance` gives the D by D covariance of the entire mixture,
which can contain cross-feature covariance when component means differ.
For a full-covariance model, `is_diagonal` is false and
`diagonal_variances` is empty. The text format `VCTK_DGMM 1 K D` keeps
diagonal models compact across `dumps()` and `loads()`.

## Reuse a model

A fitted model has normalized empirical component weights. Its component
covariances are inverse expected precisions. To create a model directly, pass
K weights, K by D means and K positive-definite D by D covariance matrices
to `vctk.GaussianMixture(weights, means, covariances)`.

`model.responsibilities(x)` computes Gaussian posterior probabilities for
new samples. These can differ from the variational training assignments.
`model.expected_responsibilities(x, covariances)` incorporates uncertainty
in the expected component log scores. `predict` returns zero-based labels,
`log_density` returns one log density per row and `score` returns their
mean in nats per row. `conditional(indices, values)` returns a model on
the remaining features in their original order.

The text returned by `dumps()` uses the C++ model format and stores the
mixture parameters. Save diagnostics, fit controls and data provenance
separately for reproducible experiments. Invalid numerical inputs raise
`ValueError`. Computation or model I/O failures raise `RuntimeError`.
