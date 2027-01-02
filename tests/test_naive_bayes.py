import unittest

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB

from src.naive_bayes import MultinomialNaiveBayes


class MultinomialNaiveBayesTests(unittest.TestCase):
    def setUp(self):
        self.X = np.array([
            [2.0, 1.0, 0.0],
            [1.0, 2.0, 0.0],
            [0.0, 1.0, 3.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
        ])
        self.y = np.array([0, 0, 1, 1, 1])

    def test_matches_hand_calculation_and_sklearn_sparse_and_dense(self):
        alpha = 1.0
        scratch_dense = MultinomialNaiveBayes(alpha=alpha).fit(self.X, self.y)
        scratch_sparse = MultinomialNaiveBayes(alpha=alpha).fit(csr_matrix(self.X), self.y)
        ref = MultinomialNB(alpha=alpha).fit(self.X, self.y)

        # Kiểm tra tính tay cho lớp 0: counts=[3, 3, 0], tổng=6, V=3 -> (c+1)/(6+3)
        np.testing.assert_allclose(scratch_dense.class_log_prior_, np.log([2 / 5, 3 / 5]))
        np.testing.assert_allclose(
            scratch_dense.feature_log_prob_[0],
            np.log(np.array([4.0, 4.0, 1.0]) / 9.0),
        )
        np.testing.assert_allclose(scratch_dense.feature_log_prob_, ref.feature_log_prob_)
        np.testing.assert_allclose(scratch_sparse.feature_log_prob_, ref.feature_log_prob_)

        X_test = csr_matrix([[3.0, 0.0, 0.0], [0.0, 0.0, 4.0]])
        np.testing.assert_array_equal(scratch_dense.predict(X_test), ref.predict(X_test))
        np.testing.assert_array_equal(scratch_sparse.predict(X_test), ref.predict(X_test))
        np.testing.assert_allclose(scratch_sparse.predict_proba(X_test), ref.predict_proba(X_test))

    def test_validation_guards(self):
        for bad_alpha in (0, -1.0, np.nan, np.inf, True):
            with self.assertRaises(ValueError):
                MultinomialNaiveBayes(alpha=bad_alpha)

        with self.assertRaises(RuntimeError):
            MultinomialNaiveBayes().predict(self.X)

        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().fit(np.array([[-1.0, 0.0], [1.0, 0.0]]), np.array([0, 1]))

        with self.assertRaises(ValueError):
            MultinomialNaiveBayes().fit(self.X, np.array([0, 0, 0, 0, 0]))

        model = MultinomialNaiveBayes().fit(self.X, self.y)
        with self.assertRaises(ValueError):
            model.predict(np.ones((2, 2)))


if __name__ == "__main__":
    unittest.main()
