import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix

from src.models.logistic_regression import LogisticRegressionScratch, _loss_gradient, _sigmoid


class LogisticRegressionTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[-2, -1], [-1, -2], [-1, 0], [1, 0], [1, 2], [2, 1]], dtype=float)
        self.y = np.array([0, 0, 0, 1, 1, 1])

    def test_gradient_matches_finite_differences_with_l2_and_bias(self):
        weights, bias, l2, epsilon = np.array([0.2, -0.3]), 0.17, 0.07, 1e-6
        for X in (self.X, csr_matrix(self.X)):
            _, gradient, bias_gradient = _loss_gradient(X, self.y, weights, bias, l2)
            for index in range(len(weights)):
                delta = np.zeros_like(weights)
                delta[index] = epsilon
                plus = _loss_gradient(X, self.y, weights + delta, bias, l2)[0]
                minus = _loss_gradient(X, self.y, weights - delta, bias, l2)[0]
                self.assertAlmostEqual(gradient[index], (plus - minus) / (2 * epsilon), places=7)
            plus = _loss_gradient(X, self.y, weights, bias + epsilon, l2)[0]
            minus = _loss_gradient(X, self.y, weights, bias - epsilon, l2)[0]
            self.assertAlmostEqual(bias_gradient, (plus - minus) / (2 * epsilon), places=7)

    def test_extreme_scores_and_loss_are_finite(self):
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            np.testing.assert_allclose(_sigmoid(np.array([-1000., 0., 1000.])), [0, 0.5, 1])
            loss, gradient, bias_gradient = _loss_gradient(
                np.array([[-1000.], [1000.]]), np.array([1, 0]), np.ones(1), 0, 0,
            )
        self.assertAlmostEqual(loss, 1000)
        self.assertTrue(np.isfinite(gradient).all())
        self.assertTrue(np.isfinite(bias_gradient))

    def test_learning_dense_sparse_reproducibility_and_callback(self):
        original = self.X.copy()
        calls = []
        parameters = {"epochs": 40, "batch_size": 2, "random_state": 42}
        dense = LogisticRegressionScratch(**parameters).fit(self.X, self.y, lambda *args: calls.append(args))
        sparse = LogisticRegressionScratch(**parameters).fit(csr_matrix(self.X), self.y)
        again = LogisticRegressionScratch(**parameters).fit(self.X, self.y)
        np.testing.assert_allclose(dense.coef_, sparse.coef_, atol=1e-12)
        np.testing.assert_array_equal(dense.coef_, again.coef_)
        np.testing.assert_array_equal(dense.predict(self.X), self.y)
        np.testing.assert_array_equal(self.X, original)
        self.assertLess(dense.loss_curve_[-1], dense.loss_curve_[0])
        self.assertEqual([epoch for epoch, _ in calls], list(range(1, 41)))
        probabilities = dense.predict_proba(self.X)
        self.assertEqual(probabilities.shape, (6, 2))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1)
        np.testing.assert_array_equal((probabilities[:, 1] >= 0.5).astype(int), dense.predict(self.X))

    def test_validation_and_unfitted_prediction(self):
        model = LogisticRegressionScratch(epochs=2)
        with self.assertRaises(RuntimeError):
            model.predict(self.X)
        for X, y in [(self.X, [0] * 6), (self.X, [0, 1]), (self.X, [0, 0, 0, 1, 1, 2]),
                     (np.array([[np.nan], [1]]), [0, 1]), (np.empty((0, 2)), [])]:
            with self.assertRaises(ValueError):
                model.fit(X, y)
        for parameters in [{"learning_rate": 0}, {"l2": -1}, {"epochs": 0}, {"batch_size": 0},
                           {"learning_rate": np.nan}, {"random_state": -1}, {"epochs": 1.5}]:
            with self.assertRaises(ValueError):
                LogisticRegressionScratch(**parameters)
        model.fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.predict(np.ones((2, 3)))

    def test_failed_fit_invalidates_model_and_serialization_round_trip(self):
        model = LogisticRegressionScratch(epochs=2)

        def fail(*args):
            raise RuntimeError("callback failure")

        with self.assertRaises(RuntimeError):
            model.fit(self.X, self.y, fail)
        with self.assertRaises(RuntimeError):
            model.predict(self.X)
        model.fit(self.X, self.y)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.joblib"
            joblib.dump(model, path)
            restored = joblib.load(path)
            np.testing.assert_array_equal(restored.predict(self.X), model.predict(self.X))


if __name__ == "__main__":
    unittest.main()
