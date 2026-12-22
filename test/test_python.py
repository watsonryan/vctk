## @file test_python.py
# @brief Exercise fitting and model reuse against a built or relocated extension.
# @author Watson
"""Run with the directory that contains the VCTK extension as the first argument."""

from pathlib import Path
import sys
import unittest

import numpy as np

if __name__ == "__main__":
    module_dir = Path(sys.argv.pop(1)).resolve()
    sys.path.insert(0, str(module_dir))

import vctk


class PythonAdapter(unittest.TestCase):
    """Check array order, ownership, posteriors, analytical moments and errors."""

    def test_weighted_fit(self):
        options = vctk.FitOptions()
        options.max_components = 1
        options.execution = vctk.Execution.serial
        options.record_history = True
        samples = np.array([[-1.0], [2.0]])
        weights = np.array([1.0, 2.0])
        fitted = vctk.fit_vdp(samples, options, weights=weights)
        repeated = vctk.fit_vdp(samples[[0, 1, 1]], options)
        self.assertTrue(fitted.diagnostics.converged)
        self.assertTrue(fitted.diagnostics.history)
        self.assertEqual(fitted.diagnostics.peak_threads, 1)
        self.assertAlmostEqual(fitted.objective, repeated.objective)
        np.testing.assert_allclose(fitted.diagnostics.effective_counts, [3.0])
        np.testing.assert_allclose(fitted.model.means, [[0.75]])
        np.testing.assert_allclose(fitted.responsibilities, np.ones((2, 1)))
        covariances = np.full((2, 1, 1), 0.4)
        uncertain = vctk.fit_vdp(samples, options, weights=weights, covariances=covariances)
        np.testing.assert_allclose(uncertain.model.covariances - fitted.model.covariances, 0.3)
        # Results obtained from a temporary fit retain their storage.
        model = vctk.fit_vdp(samples, options, initial=np.ones((2, 1))).model
        np.testing.assert_array_equal(model.predict(samples), [0, 0])

    def test_weighted_diagonal_fit(self):
        samples = np.array([[-1.0, 1.0], [2.0, 3.0]])
        options = vctk.FitOptions()
        options.max_components = 1
        fit = vctk.fit_dgmm(samples, options, weights=[1.0, 2.0], initial=np.ones((2, 1)))
        repeated = vctk.fit_dgmm(samples[[0, 1, 1]], options)
        self.assertTrue(fit.model.is_diagonal)
        self.assertEqual(fit.model.diagonal_variances.shape, (1, 2))
        self.assertAlmostEqual(fit.objective, repeated.objective)
        np.testing.assert_allclose(fit.diagnostics.effective_counts, [3.0])
        np.testing.assert_allclose(fit.model.diagonal_variances, repeated.model.diagonal_variances)
        with self.assertRaises(ValueError):
            vctk.fit_dgmm(samples, options, initial=np.zeros((2, 1)))

    def test_search_controls(self):
        options = vctk.FitOptions()
        self.assertEqual(options.posterior_policy, vctk.PosteriorPolicy.consistent)
        self.assertFalse(options.verbose)
        samples = np.array([[-1.], [2.]])
        for field, invalid in (("min_split_cluster_obs", 1), ("min_split_partition_obs", 0),
                               ("fenergy_delta", -1.), ("absolute_tolerance", -1.),
                               ("zero_cutoff", 0.)):
            with self.subTest(field=field):
                default = getattr(options, field)
                setattr(options, field, invalid)
                with self.assertRaises(ValueError):
                    vctk.fit_vdp(samples, options)
                setattr(options, field, default)
        options.sparse = True
        options.zero_cutoff = len(samples) + 1.
        with self.assertRaises(RuntimeError):
            vctk.fit_vdp(samples, options)

    def test_terminal_pruning(self):
        samples = np.array([[(-1. if i < 28 else 1.) + .15 * (i % 7 - 3)] for i in range(40)])
        options = vctk.FitOptions()
        options.execution = vctk.Execution.serial
        options.max_components = 2
        options.posterior_policy = vctk.PosteriorPolicy.terminal
        reference = vctk.fit_vdp(samples, options)
        progress = []
        options.progress_callback = progress.append
        options.pruning_cutoff = 16.
        info = vctk.fit_vdp(samples, options).diagnostics
        self.assertEqual(info.posterior_policy, vctk.PosteriorPolicy.terminal)
        self.assertTrue(progress[0].split)
        self.assertTrue(progress[-1].pruned)
        self.assertIsInstance(progress[-1], vctk.FitProgress)
        self.assertEqual(progress[-1].clusters, 1)
        self.assertEqual(progress[-1].free_energy, info.objective)
        self.assertEqual([p.outer_iteration for p in progress], list(range(len(progress))))
        np.testing.assert_allclose(info.effective_counts, [40.])
        np.testing.assert_allclose(info.parameter_counts,
                                   [reference.diagnostics.parameter_counts.max()])
        self.assertTrue(np.isfinite(info.expected_log_weights).all())

    def test_snapshot_ownership(self):
        samples = np.array([[-1., .25], [2., 3.]])
        options = vctk.FitOptions()
        options.max_components = 1
        snapshots = []

        def detach_observers(event):
            # Changing the caller's options affects only subsequent fits.
            options.progress_callback = None
            options.posterior_callback = None

        options.progress_callback = detach_observers
        options.posterior_callback = snapshots.append
        fitted = vctk.fit_vdp(samples, options, weights=[1., 2.])
        self.assertIsNone(options.posterior_callback)
        self.assertEqual(len(snapshots), 1)
        snapshot = snapshots.pop()
        self.assertIsInstance(snapshot, vctk.PosteriorSnapshot)
        self.assertAlmostEqual(snapshot.objective, fitted.objective)
        np.testing.assert_allclose(snapshot.effective_counts, [3.])
        np.testing.assert_allclose(snapshot.means, fitted.model.means)
        np.testing.assert_allclose(snapshot.covariances, fitted.model.covariances)
        np.testing.assert_allclose(snapshot.parameter_responsibilities, np.ones((2, 1)))
        assignments = snapshot.responsibilities
        del snapshot, fitted
        options.posterior_callback = snapshots.append
        with self.assertRaises(ValueError):
            vctk.fit_dgmm(samples, options)
        options.sparse = True
        with self.assertRaises(ValueError):
            vctk.fit_vdp(samples, options)
        options.sparse = False
        options.posterior_policy = vctk.PosteriorPolicy.terminal
        with self.assertRaises(ValueError):
            vctk.fit_vdp(samples, options)
        options.posterior_callback = None
        self.assertIsNone(options.posterior_callback)
        vctk.fit_vdp(samples, options)
        self.assertFalse(snapshots)
        np.testing.assert_array_equal(assignments, np.ones((2, 1)))

    def test_callback_failures(self):
        samples = np.array([[-1.], [2.]])
        options = vctk.FitOptions()
        errors = []

        def observe(context):
            errors.append(context)
            raise ValueError("secondary failure")

        def cancel(event):
            raise LookupError("requested cancellation")

        options.error_callback = observe
        self.assertIs(options.error_callback, observe)
        with self.assertRaises(ValueError):
            vctk.fit_dgmm(samples, options, weights=[-1., 1.])
        self.assertEqual(errors[-1].phase, "validation")
        for fit, field in ((vctk.fit_dgmm, "progress_callback"),
                           (vctk.fit_vdp, "posterior_callback")):
            with self.subTest(field=field):
                setattr(options, field, cancel)
                with self.assertRaisesRegex(RuntimeError, "requested cancellation"):
                    fit(samples, options)
                error = errors[-1]
                self.assertIsInstance(error, vctk.ErrorContext)
                self.assertEqual(error.algorithm, fit.__name__)
                self.assertEqual(error.phase, field)
                self.assertEqual(error.clusters, 1)
                self.assertGreaterEqual(error.outer_iteration, 0)
                self.assertTrue(np.isfinite(error.free_energy))
                self.assertIn("requested cancellation", error.message)
                setattr(options, field, None)
                info = fit(samples, options).diagnostics
                self.assertEqual(info.posterior_policy, vctk.PosteriorPolicy.consistent)
                np.testing.assert_allclose(info.parameter_counts, info.effective_counts)
        self.assertEqual(len(errors), 3)

    def test_diagonal_model(self):
        weights = np.array([1.0, 3.0])
        means = np.array([[0.0, 1.0], [2.0, -1.0]])
        variances = np.array([[1.0, 4.0], [3.0, 2.0]])
        model = vctk.GaussianMixture.create_diagonal(weights, means, variances)
        self.assertTrue(model.is_diagonal)
        np.testing.assert_allclose(model.mean, [1.5, -0.5])
        np.testing.assert_allclose(model.diagonal_variances, variances)
        dense = np.stack([np.diag(row) for row in variances])
        reference = vctk.GaussianMixture(weights, means, dense)
        self.assertFalse(reference.is_diagonal)
        self.assertEqual(reference.diagonal_variances.size, 0)
        np.testing.assert_allclose(model.log_density(means), reference.log_density(means))
        np.testing.assert_allclose(model.covariances, dense)
        np.testing.assert_allclose(model.covariance, [[3.25, -0.75], [-0.75, 3.25]])
        text = model.dumps()
        self.assertEqual(text.split()[:4], ["VCTK_DGMM", "1", "2", "2"])
        restored = vctk.GaussianMixture.loads(text)
        self.assertTrue(restored.is_diagonal)
        np.testing.assert_allclose(restored.diagonal_variances, variances)
        with self.assertRaises(ValueError):
            vctk.GaussianMixture.create_diagonal(weights, means, np.zeros_like(variances))

    def test_diagonal_reference(self):
        """Compare against direct NumPy formulas across scoring block boundaries."""
        rng = np.random.default_rng(20261221)
        for n in (1, 31, 255, 256, 257, 513):
            for k, d in ((1, 1), (2, 7), (7, 12)):
                with self.subTest(n=n, k=k, d=d):
                    x = rng.normal(size=(n, d))
                    w = rng.uniform(.05, 1., size=k)
                    w /= w.sum()
                    means = rng.normal(size=(k, d))
                    variances = np.exp(rng.normal(size=(k, d)))
                    model = vctk.GaussianMixture.create_diagonal(w, means, variances)
                    terms = (np.log(2 * np.pi * variances)
                             + (x[:, None, :] - means) ** 2 / variances)
                    log_joint = np.log(w) - .5 * terms.sum(axis=2)
                    density = np.logaddexp.reduce(log_joint, axis=1)
                    np.testing.assert_allclose(model.log_density(x), density, atol=1e-12, rtol=1e-12)
                    np.testing.assert_allclose(model.responsibilities(x),
                                               np.exp(log_joint - density[:, None]),
                                               atol=1e-12, rtol=1e-12)
                    np.testing.assert_array_equal(model.predict(x), log_joint.argmax(axis=1))
                    if d > 1:
                        observed = np.arange(0, d, 2)[::-1]
                        given = model.conditional(observed.tolist(), x[0, observed])
                        scores = np.log(w) - .5 * terms[0][:, observed].sum(axis=1)
                        expected = np.exp(scores - np.logaddexp.reduce(scores))
                        np.testing.assert_allclose(given.weights, expected, atol=1e-12, rtol=1e-12)
                        np.testing.assert_array_equal(given.diagonal_variances, variances[:, 1::2])

    def test_mixture_and_conditioning(self):
        means = np.array([[0.0, 1.0]])
        covariance = np.array([[[4.0, 2.0], [2.0, 3.0]]])
        model = vctk.GaussianMixture(np.array([2.0]), means, covariance)
        self.assertEqual(len(model), 1)
        self.assertEqual(model.dimension, 2)
        np.testing.assert_allclose(model.weights, [1.0])
        np.testing.assert_allclose(model.covariance, covariance[0])
        np.testing.assert_allclose(model.covariances, covariance)
        conditioned = model.conditional([0], np.array([2.0]))
        np.testing.assert_allclose(conditioned.mean, [2.0])
        np.testing.assert_allclose(conditioned.covariance, [[2.0]])
        restored = vctk.GaussianMixture.loads(model.dumps())
        samples = np.array([[0.0, 1.0], [0.1, 1.4], [2.0, 3.0]], order="C")
        logs = restored.log_density(samples)
        self.assertAlmostEqual(logs[0], -np.log(2 * np.pi) - 0.5 * np.log(8))
        self.assertAlmostEqual(restored.score(np.asfortranarray(samples)), logs.mean())
        np.testing.assert_allclose(restored.responsibilities(samples), np.ones((3, 1)))
        expected = restored.expected_responsibilities(samples, np.zeros((3, 2, 2)))
        np.testing.assert_allclose(expected, restored.responsibilities(samples))

    def test_input_errors(self):
        with self.assertRaises(ValueError):
            vctk.fit_vdp(np.array([[np.nan]]))
        with self.assertRaises(ValueError):
            vctk.fit_vdp(np.zeros((3, 2)), weights=[1.0, 1.0, -1.0])
        with self.assertRaises(ValueError):
            vctk.GaussianMixture(np.ones(1), np.zeros((1, 2)), np.zeros((1, 2, 2)))


if __name__ == "__main__":
    if Path(vctk.__file__).resolve().parent != module_dir:
        raise ImportError(f"Expected a VCTK extension in {module_dir}, got {vctk.__file__}")
    unittest.main()
