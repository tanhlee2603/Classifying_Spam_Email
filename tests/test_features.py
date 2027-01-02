import unittest

import pandas as pd

from src.features import build_engineered_features, build_features, extra_features


def sample():
    texts = {"train": ["Free prize!! $5", "project meeting"],
             "validation": ["free lottery !!!!"], "test": ["holiday"]}
    return {name: pd.DataFrame({"text": t, "clean_text": [s.lower() for s in t]})
            for name, t in texts.items()}


class FeatureTests(unittest.TestCase):
    def test_train_validation_only_is_supported(self):
        splits = {name: frame for name, frame in sample().items() if name != "test"}
        _, _, matrices = build_engineered_features(splits)
        self.assertEqual(set(matrices), {"train", "validation"})

    def test_fit_on_train_only(self):
        vectorizer, matrices = build_features(sample())
        self.assertNotIn("lottery", vectorizer.vocabulary_)
        self.assertNotIn("holiday", vectorizer.vocabulary_)
        columns = {matrix.shape[1] for matrix in matrices.values()}
        self.assertEqual(columns, {len(vectorizer.vocabulary_)})

    def test_extra_counts(self):
        row = extra_features(pd.Series(["AB!! $"])).iloc[0]
        self.assertEqual((row["exclamations"], row["dollars"], row["length"]), (2, 1, 6))
        self.assertAlmostEqual(row["uppercase_ratio"], 2 / 6)

    def test_scaler_fit_on_train_only(self):
        vectorizer, scaler, matrices = build_engineered_features(sample())
        self.assertEqual(scaler.max_abs_[0], 2)  # validation có 4 dấu "!"
        for matrix in matrices.values():
            self.assertEqual(matrix.shape[1], len(vectorizer.vocabulary_) + 4)


if __name__ == "__main__":
    unittest.main()
