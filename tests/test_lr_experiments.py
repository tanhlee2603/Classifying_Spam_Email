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

from src.preprocessing import clean_text
from src.run_logistic_regression import predict_texts, run_experiments


def sample_splits():
    train = pd.DataFrame({
        "text": ["Subject: project meeting today", "Subject: team agenda tomorrow",
                 "Subject: free prize dollars!", "Subject: win cash bonus!!"],
        "spam": [0, 0, 1, 1],
    })
    validation = pd.DataFrame({
        "text": ["Subject: project agenda validationonly", "Subject: free bonus dollars!!!"], "spam": [0, 1],
    })
    for data in (train, validation):
        data["clean_text"] = data["text"].map(clean_text)
    return {"train": train, "validation": validation}


class ExperimentTests(unittest.TestCase):
    def test_runner_artifacts_round_trip_without_test_input_or_vocabulary_leakage(self):
        parameters = {"learning_rate": 1.0, "epochs": 3, "batch_size": 2, "l2": 0.0001, "random_state": 42}
        grid = {"learning_rate": (1.0,), "l2": (0.0001, 0.001), "epochs": (3,)}
        splits = sample_splits()
        with tempfile.TemporaryDirectory() as directory:
            with patch("src.run_logistic_regression.BASELINE_PARAMETERS", parameters), patch(
                "src.run_logistic_regression.TUNING_GRID", grid,
            ):
                result = run_experiments(splits, {"source": "synthetic"}, directory)
            root = result["directory"]
            self.assertEqual(len(result["comparison"]), 4)
            selection = json.loads((root / "selection.json").read_text())
            self.assertFalse(selection["test_evaluated"])
            artifact = joblib.load(root / "best_model.joblib")
            self.assertNotIn("validationonly", artifact["vectorizer"].vocabulary_)
            predictions = predict_texts(artifact, splits["validation"]["text"].tolist())
            self.assertEqual(predictions.shape, (2,))
            self.assertTrue(np.isin(predictions, [0, 1]).all())
            for row in result["comparison"].to_dict("records"):
                path = root / "runs" / row["run_id"]
                self.assertEqual(len(pd.read_csv(path / "history.csv")), 3)
                self.assertEqual(json.loads((path / "summary.json").read_text())["status"], "completed")
            self.assertEqual(len(list((root / "figures").glob("*.png"))), 3)
            with self.assertRaises(TypeError):
                predict_texts(artifact, "one email")
            with self.assertRaises(ValueError):
                predict_texts(artifact, ["Subject: !!!"])

    def test_cross_split_duplicates_block_training_before_creating_outputs(self):
        splits = sample_splits()
        splits["validation"].loc[0, "clean_text"] = splits["train"].loc[0, "clean_text"]
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "Cross-split"):
                run_experiments(splits, {}, directory)
            self.assertEqual(list(Path(directory).iterdir()), [])


if __name__ == "__main__":
    unittest.main()
