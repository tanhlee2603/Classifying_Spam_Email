import unittest

import numpy as np

from src.model.naive_bayes_bayes import evaluate_models, train_and_tune_nb


class NaiveBayesTests(unittest.TestCase):
    def test_train_and_tune_nb_returns_baseline_best_and_history(self):
        X_train = np.array([[3, 0], [2, 0], [0, 3], [0, 2], [4, 1], [1, 4]])
        y_train = np.array([0, 0, 1, 1, 0, 1])
        X_val = np.array([[2, 0], [0, 2], [3, 1], [1, 3]])
        y_val = np.array([0, 1, 0, 1])

        baseline, best, history_df = train_and_tune_nb(X_train, y_train, X_val, y_val, alphas=(0.1, 0.5))
        self.assertEqual(baseline.alpha, 1.0)
        self.assertIn(best.alpha, (1.0, 0.1, 0.5))
        self.assertEqual(len(history_df), 3)
        self.assertGreaterEqual(history_df["val_f1_spam"].max(), history_df.iloc[0]["val_f1_spam"])
        evaluate_models([("Baseline", baseline), ("Best", best)], X_val, y_val)


if __name__ == "__main__":
    unittest.main()
