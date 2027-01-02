"""Chạy chốt SVM theo TRAINING.md. Chạy từ gốc repo: python -m src.final_svm"""
import hashlib
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.features import build_features
from src.preprocessing import SPLIT_NAMES, clean_new_email, preprocess
from src.svm import LinearSVMModel, check_loss_gradient
from src.training import TrainingRun, measure_prediction


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    splits = {k: preprocess(pd.read_csv(f"datasets/{k}.csv")) for k in SPLIT_NAMES}
    vectorizer, matrices = build_features(splits)            # fit trên train
    X_train, X_val = matrices["train"], matrices["validation"]
    y_train = splits["train"]["spam"].to_numpy()
    y_val = splits["validation"]["spam"].to_numpy()

    audit_file = Path("reports/eda/data_audit.json")
    data = {
        "clean_split_rows": {k: len(v) for k, v in splits.items()},
        "sha256": {k: hashlib.sha256(Path(f"datasets/{k}.csv").read_bytes()).hexdigest()
                   for k in SPLIT_NAMES},
        "audit": json.loads(audit_file.read_text(encoding="utf-8")) if audit_file.exists() else None,
    }
    model = LinearSVMModel(C=1, lr=10, epochs=50)
    config = {
        "model": "linear_svm", "seed": 42,
        "parameters": {**model.params, "batch": 64},
        "features": {"type": "tfidf", "ngram_range": list(vectorizer.ngram_range),
                     "stop_words": vectorizer.stop_words, "columns": X_train.shape[1]},
        "data": data,
    }

    with TrainingRun(config) as run:
        error = check_loss_gradient(X_train, y_train * 2.0 - 1)
        run.summary["gradient_check_relative_error"] = float(error)
        run.summary["loss_definition"] = "||w||^2/(2*C*n) + mean hinge; bias khong regularize"

        started = time.perf_counter()
        model.fit(X_train, y_train, on_epoch=run.log_epoch)
        run.summary["train_time_s"] = time.perf_counter() - started

        y_pred, model_only = measure_prediction(model.predict, X_val)
        run.record_validation(y_val, y_pred)

        def predict_texts(texts):
            return model.predict(vectorizer.transform([clean_new_email(t) for t in texts]))

        _, end_to_end = measure_prediction(predict_texts, splits["validation"]["text"].tolist())
        run.summary["prediction_timing"] = {"model_only": model_only, "end_to_end": end_to_end}

        history = pd.read_csv(run.directory / "history.csv")
        plt.figure(figsize=(8, 4))
        plt.plot(history["epoch"], history["train_loss"])
        plt.xlabel("Epoch")
        plt.ylabel("Train loss (hinge + L2)")
        plt.title("Linear SVM: C=1, lr=10")
        plt.tight_layout()
        plt.savefig(run.directory / "loss.png", dpi=150)
        plt.close()

        print(f"Sai số gradient: {error:.1e}")
        print(json.dumps(run.summary["validation"], indent=2))
        print("run_id:", run.directory.name)


if __name__ == "__main__":
    main()