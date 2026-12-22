from pathlib import Path

import pandas as pd


def load_dataset(path=None):
    if path is None:
        path = Path(__file__).resolve().parent.parent / "dataset" / "emails.csv"
    data = pd.read_csv(path)
    missing = {"text", "spam"} - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")
    return data


def remove_duplicates(data):
    return data.drop_duplicates()
