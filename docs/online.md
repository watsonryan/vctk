<!--
@file online.md
@brief Use Gaussian sufficient statistics, forgetting and rolling windows.
@author Watson
-->

# Streaming Gaussian mixtures

Use `vctk::OnlineGaussianMixture` to accumulate sufficient statistics for an ordered sequence of batches. Each component keeps a stable ID, effective sample count, mean and centered scatter. An update processes each row once at its current assignment. Older assignments remain fixed. This is an incremental estimate of Gaussian moments. It does not run variational inference over the stream.

## Start with a known partition

The first batch needs assignments. These can come from a batch learner, a hand-labeled calibration set or a known experimental grouping. Each row of `q` describes one observation and sums to one. The component order follows `statistics()`.

```cpp
#include <vctk/statistics/online.hpp>
#include <iostream>

int main() {
  auto stream = vctk::OnlineGaussianMixture::create(
      1, 2, {.forgetting = 0.98, .window_batches = 40});
  if (!stream) return 1;

  Eigen::MatrixXd x(4, 1), q(4, 2);
  x << -3, -1, 1, 3;
  q << 1, 0,
       1, 0,
       0, 1,
       0, 1;
  if (!stream->update(x, q)) return 2;

  Eigen::MatrixXd next(2, 1);
  next << -1.5, 1.2;
  if (!stream->update_posterior(next)) return 3;
  auto model = stream->model();
  if (!model) return 4;
  std::cout << model->means() << '\n';
}
```

`update_posterior` computes probabilities for the whole incoming batch under the last exported parameter values, including any configured covariance ridge. It uses the pre-update state even when the incoming batch will evict the oldest batch. Calling `model()` beforehand is optional. With inferred assignments, changing batch boundaries can change the result. For reproducible replay, store the batch boundaries and all explicit lifecycle events.

## Interpret the statistics

Let `xᵢ` be an observation mean, `Cᵢ` its within-observation covariance and
`rᵢ` its assignment to one component including any accumulated forgetting.
That component stores mass, mean and centered scatter.

```text
m = Σᵢ rᵢ
μ = (Σᵢ rᵢ xᵢ) / m
S = Σᵢ rᵢ [Cᵢ + (xᵢ − μ)(xᵢ − μ)ᵀ]
```

The export uses normalized masses and the maximum likelihood covariance `S/m` plus `covariance_ridge` times the identity. The ridge defaults to zero. It leaves stored scatter unchanged. A rank-deficient component needs more data or a positive ridge before export.

Pass an optional vector of `N` finite, exactly symmetric positive-semidefinite matrices as the last argument to either update. These matrices describe uncertainty of the observations in the same coordinate system as their means. Omission means point data. Supplied covariances contribute positive within-observation scatter. This convention does not deconvolve sensor noise.

With uncertainty, `update_posterior` normalizes exponentiated expected
log scores. For Gaussian covariance `Σₖ`, observation i receives the
correction `−trace(Σₖ⁻¹ Cᵢ) / 2`. For point data this reduces to ordinary
posterior assignment. The same calculation is available through
`GaussianMixture::expected_responsibilities`.

## Forgetting, windows and component IDs

Each successful batch multiplies previous masses and scatters by `forgetting`, which lies in `(0,1]`. The default value 1 preserves all mass. A finite `window_batches` retains just the latest batches, with geometric decay inside that window. Zero retains the full history in aggregate form. The initial batch has the same retention rules as later batches.

- `birth()` appends a new empty component and returns a fresh ID. Supply a fixed-assignment update with an extra column to give it mass.
- `retire(id)` removes that component and its stored history. It preserves every other ID. Column indices can change. At least one component must remain.
- A component can become empty after eviction. Inspect `statistics()` and explicitly seed or retire empty components. Both `model()` and `update_posterior()` require positive mass for every active component.
- Failed updates preserve counts, history and IDs. Copy the stream before a speculative series of operations to keep a rollback point. Serializing an exported `GaussianMixture` saves the density alone. Keep the accumulator to continue learning with the same decay history.

For `K` components, `D` features and `N` rows, the fixed-assignment point update uses `O(NKD²)` arithmetic and `O(KD²)` auxiliary storage. A window of `W` batches stores up to `W` collections of component summaries. Eviction rebuilds from retained summaries in `O(WKD²)` work to avoid unstable subtraction. Posterior assignment additionally forms an `N` by `K` matrix. Validating supplied covariances adds `O(ND³)` work.
