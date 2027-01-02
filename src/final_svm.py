"""Chạy chốt SVM theo TRAINING.md. Chạy từ gốc repo: python -m src.final_svm"""
import hashlib
import json
import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from src.features import build_features
from src.preprocessing import clean_new_email, preprocess
from src.svm import LinearSVMModel, check_loss_gradient
from src.training import TrainingRun, measure_prediction


SVM_PARAMETERS = {"C": 1, "lr": 10, "epochs": 50}


def run_final_svm(clean_splits, manifest, output_root=None):
    """Kiểm chứng cấu hình từ main; không tự tuning hoặc chọn model toàn nhóm."""
    splits = {name: clean_splits[name] for name in ("train", "validation")}
    for name, frame in splits.items():
        if frame.empty or not {"text", "clean_text", "spam"}.issubset(frame.columns):
            raise ValueError(f"{name}: missing data/columns")
        if (frame["clean_text"].duplicated().any() or not frame["spam"].isin([0, 1]).all()
                or not frame["clean_text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all()):
            raise ValueError(f"{name}: invalid labels, empty or duplicate cleaned content")
    if set(splits["train"]["clean_text"]) & set(splits["validation"]["clean_text"]):
        raise ValueError("Cross-split duplicates remain; stop training")
    vectorizer, matrices = build_features(splits)            # fit trên train
    X_train, X_val = matrices["train"], matrices["validation"]
    y_train = splits["train"]["spam"].to_numpy()
    y_val = splits["validation"]["spam"].to_numpy()

    data = {
        "clean_split_rows": {k: len(v) for k, v in splits.items()},
        "audit": manifest,
    }
    model = LinearSVMModel(**SVM_PARAMETERS)
    config = {
        "model": "linear_svm", "seed": 42,
        "parameters": {**model.params, "batch": 64},
        "features": {"type": "tfidf", "ngram_range": list(vectorizer.ngram_range),
                     "stop_words": vectorizer.stop_words, "columns": X_train.shape[1]},
        "data": data,
        "source_sha256": hashlib.sha256((Path(__file__).parent / "svm.py").read_bytes()).hexdigest(),
    }

    with TrainingRun(config, output_root) as run:
        error = check_loss_gradient(X_train, y_train * 2.0 - 1)
        run.summary["gradient_check_relative_error"] = float(error)
        run.summary["loss_definition"] = "||w||^2/(2*C*n) + mean hinge; bias khong regularize"

        started = time.perf_counter()

        def on_epoch(epoch, loss):
            score = f1_score(y_val, model.predict(X_val), pos_label=1, zero_division=0)
            run.log_epoch(epoch, loss, float(score))

        model.fit(X_train, y_train, on_epoch=on_epoch)
        run.summary["train_time_s"] = time.perf_counter() - started

        y_pred, model_only = measure_prediction(model.predict, X_val)
        run.record_validation(y_val, y_pred)

        def predict_texts(texts):
            return model.predict(vectorizer.transform([clean_new_email(t) for t in texts]))

        _, end_to_end = measure_prediction(predict_texts, splits["validation"]["text"].tolist())
        run.summary["prediction_timing"] = {"model_only": model_only, "end_to_end": end_to_end}
        joblib.dump({"model": model, "vectorizer": vectorizer}, run.directory / "model.joblib")

        history = pd.read_csv(run.directory / "history.csv")
        figure, axes = plt.subplots(1, 2, figsize=(11, 4))
        axes[0].plot(history["epoch"], history["train_loss"])
        axes[0].set(xlabel="Epoch", ylabel="Hinge + L2", title="Linear SVM: training loss")
        axes[1].plot(history["epoch"], history["validation_f1"])
        axes[1].set(xlabel="Epoch", ylabel="F1 spam", ylim=(0, 1), title="Linear SVM: validation")
        figure.tight_layout()
        figure.savefig(run.directory / "learning_curves.png", dpi=150)
        plt.close(figure)
        figure, ax = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(
            np.array(run.summary["validation"]["confusion_matrix"]), display_labels=["Ham (0)", "Spam (1)"],
        ).plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title("Linear SVM: validation confusion matrix")
        figure.tight_layout()
        figure.savefig(run.directory / "confusion_matrix.png", dpi=150)
        plt.close(figure)

        print(f"Sai số gradient: {error:.1e}")
        print(json.dumps(run.summary["validation"], indent=2))
        print("run_id:", run.directory.name)
    return {"directory": run.directory, "summary": run.summary, "parameters": dict(model.params)}


def main():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "reports" / "eda" / "data_audit.json").read_text(encoding="utf-8"))
    splits = {}
    for name in ("train", "validation"):
        path = root / "datasets" / f"{name}.csv"
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["split_sha256"][name]:
            raise ValueError(f"{name} checksum differs from data audit; regenerate data preparation first")
        splits[name] = preprocess(pd.read_csv(path))
    run_final_svm(splits, manifest)


if __name__ == "__main__":
    main()
