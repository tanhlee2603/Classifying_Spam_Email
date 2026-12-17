import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import load_dataset, remove_duplicates


class DataTests(unittest.TestCase):
    def test_load_dataset(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "emails.csv"
            path.write_text("text,spam\nhello,0\n", encoding="utf-8")
            data = load_dataset(path)
        self.assertEqual(data.to_dict("records"), [{"text": "hello", "spam": 0}])

    def test_missing_label_column(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "emails.csv"
            path.write_text("text\nhello\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "spam"):
                load_dataset(path)

    def test_duplicates_preserve_conflicting_labels_and_original(self):
        data = pd.DataFrame({"text": ["hello"] * 3, "spam": [0, 0, 1]})
        original = data.copy()
        result = remove_duplicates(data)
        self.assertEqual(result["spam"].tolist(), [0, 1])
        pd.testing.assert_frame_equal(data, original)


if __name__ == "__main__":
    unittest.main()
