import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import joblib
import matplotlib

matplotlib.use("Agg")

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.final_svm import run_final_svm
from src.preprocessing import clean_text
from src.svm import LinearSVMModel, check_loss_gradient


class SVMTests(unittest.TestCase):
    def setUp(self):
        self.X = csr_matrix([[-2., -1], [-1, -2], [1, 2], [2, 1]])
        self.y = np.array([0, 0, 1, 1])

    def test_gradient_check_supports_small_sparse_vocabulary(self):
        self.assertLess(check_loss_gradient(self.X, self.y * 2. - 1), 1e-5)

    def test_callback_predictions_reproducibility_and_validation(self):
        model = LinearSVMModel(C=1, lr=1, epochs=20)
        calls = []

        def callback(epoch, loss):
            calls.append((epoch, loss, model.predict(self.X)))

        model.fit(self.X, self.y, callback)
        np.testing.assert_array_equal(model.predict(self.X), self.y)
        repeat = LinearSVMModel(C=1, lr=1, epochs=20).fit(self.X, self.y)
        np.testing.assert_array_equal(model.w, repeat.w)
        self.assertEqual(len(calls), 20)
        self.assertTrue(all(np.isfinite(loss) for _, loss, _ in calls))
        for kwargs in ({"C": 0}, {"lr": np.nan}, {"epochs": 0}):
            with self.assertRaises(ValueError):
                LinearSVMModel(**kwargs)
        with self.assertRaises(RuntimeError):
            LinearSVMModel().predict(self.X)
        with self.assertRaises(ValueError):
            model.fit(self.X, [0, 0, 1, 2])
        with self.assertRaises(ValueError):
            model.predict(csr_matrix(np.ones((2, 3))))

    def test_runner_train_validation_only_and_saved_predictions(self):
        splits = {
            "train": pd.DataFrame({"text": ["project meeting", "team agenda", "free prize!!", "cash bonus!"],
                                   "spam": [0, 0, 1, 1]}),
            "validation": pd.DataFrame({"text": ["project agenda validationonly", "free bonus!!!"], "spam": [0, 1]}),
        }
        for frame in splits.values():
            frame["clean_text"] = frame["text"].map(clean_text)
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.final_svm.SVM_PARAMETERS", {"C": 1, "lr": 1, "epochs": 3}):
                result = run_final_svm(splits, {"source": "synthetic"}, directory)
            path = result["directory"]
            self.assertEqual(len(pd.read_csv(path / "history.csv")), 3)
            summary = json.loads((path / "summary.json").read_text())
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["validation"]["samples"], 2)
            artifact = joblib.load(path / "model.joblib")
            self.assertNotIn("validationonly", artifact["vectorizer"].vocabulary_)
            labels = artifact["model"].predict(artifact["vectorizer"].transform(splits["validation"]["clean_text"]))
            self.assertTrue(np.isin(labels, [0, 1]).all())
            self.assertTrue((path / "learning_curves.png").exists())
            self.assertTrue((path / "confusion_matrix.png").exists())
            self.assertEqual(summary["prediction_timing"]["model_only"]["batch_size"], 2)
            splits["validation"].loc[0, "clean_text"] = splits["train"].loc[0, "clean_text"]
            with self.assertRaisesRegex(ValueError, "Cross-split"):
                run_final_svm(splits, {}, directory)


if __name__ == "__main__":
    unittest.main()
