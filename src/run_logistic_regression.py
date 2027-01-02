"""Baseline, feature engineering và tuning LR; chỉ sử dụng train/validation."""
import hashlib
import json
import time
from datetime import datetime, timezone
from itertools import product
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.metrics import ConfusionMatrixDisplay, f1_score

from src.features import build_engineered_features, build_features, extra_features
from src.models.logistic_regression import LogisticRegressionScratch
from src.preprocessing import clean_new_email, preprocess
from src.training import TrainingRun, measure_prediction

BASELINE_PARAMETERS = {
    "learning_rate": 1.0, "epochs": 200, "batch_size": 128,
    "l2": 0.0001, "random_state": 42,
}
TUNING_GRID = {"learning_rate": (0.1, 1.0), "l2": (0.0, 0.0001, 0.001), "epochs": (100, 200)}
FEATURES = ("unigram", "bigram", "unigram_extra")


def predict_texts(artifact, texts):
    """Dùng lại đúng preprocessing/vectorizer/scaler đã fit của cấu hình được lưu."""
    if isinstance(texts, str):
        raise TypeError("Pass a sequence of emails, not a single string")
    raw = pd.Series(list(texts), dtype=object)
    if raw.empty:
        raise ValueError("Email batch must not be empty")
    clean = raw.map(clean_new_email)
    matrix = artifact["vectorizer"].transform(clean)
    if artifact["scaler"] is not None:
        extras = artifact["scaler"].transform(extra_features(raw))
        matrix = hstack([matrix, csr_matrix(extras)]).tocsr()
    return artifact["model"].predict(matrix)


def _rank(row):
    return (-row["f1_spam"], -row["precision_spam"], row["columns"], row["epochs"], row["order"])


def _trial(splits, manifest, feature, vectorizer, scaler, matrices, parameters, stage, directory, order):
    X_train, X_val = matrices["train"], matrices["validation"]
    y_train = splits["train"]["spam"].to_numpy()
    y_val = splits["validation"]["spam"].to_numpy()
    config = {
        "model": "logistic_regression", "implementation": "from_scratch", "stage": stage,
        "parameters": parameters, "seed": parameters["random_state"],
        "features": {
            "name": feature, "ngram_range": list(vectorizer.ngram_range),
            "stop_words": vectorizer.stop_words, "columns": X_train.shape[1],
            "scaler": "MaxAbsScaler (train only)" if scaler is not None else None,
        },
        "data": {"audit": manifest, "clean_rows": {name: len(part) for name, part in splits.items()}},
        "loss": "mean binary cross-entropy + l2/2 * sum(weights**2); bias not regularized",
        "source_sha256": {
            name: hashlib.sha256((Path(__file__).parent / name).read_bytes()).hexdigest()
            for name in ("models/logistic_regression.py", "features.py", "preprocessing.py")
        },
    }
    model = LogisticRegressionScratch(**parameters)
    artifact = {"model": model, "vectorizer": vectorizer, "scaler": scaler, "feature": feature}
    print(f"LR {stage}: {feature}, {parameters}", flush=True)
    with TrainingRun(config, directory / "runs") as run:
        def record_epoch(epoch, loss):
            score = f1_score(y_val, model.predict(X_val), pos_label=1, zero_division=0)
            run.log_epoch(epoch, loss, float(score))

        started = time.perf_counter()
        model.fit(X_train, y_train, on_epoch=record_epoch)
        run.summary["train_time_s"] = time.perf_counter() - started
        predictions, model_timing = measure_prediction(model.predict, X_val)
        run.record_validation(y_val, predictions)
        _, full_timing = measure_prediction(
            lambda texts: predict_texts(artifact, texts), splits["validation"]["text"].tolist(),
        )
        run.summary["prediction_timing"] = {"model_only": model_timing, "end_to_end": full_timing}
    metrics = run.summary["validation"]
    row = {
        "order": order, "run_id": run.directory.name, "stage": stage, "feature": feature,
        "columns": X_train.shape[1], **parameters,
        **{name: metrics[name] for name in ("accuracy", "precision_spam", "recall_spam", "f1_spam")},
        "train_time_s": run.summary["train_time_s"],
        "model_batch_s": model_timing["median_batch_s"],
        "end_to_end_batch_s": full_timing["median_batch_s"],
    }
    print(f"  validation F1 spam={row['f1_spam']:.6f}, train={row['train_time_s']:.2f}s", flush=True)
    return {"row": row, "artifact": artifact, "directory": run.directory, "summary": run.summary}


def _save_figures(directory, comparison, best):
    figures = directory / "figures"
    figures.mkdir()
    history = pd.read_csv(best["directory"] / "history.csv")
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"])
    axes[0].set(title="Training objective (BCE + L2)", xlabel="Epoch", ylabel="Loss")
    axes[1].plot(history["epoch"], history["validation_f1"])
    axes[1].set(title="Validation F1: spam", xlabel="Epoch", ylabel="F1", ylim=(0, 1))
    figure.tight_layout()
    figure.savefig(figures / "learning_curves.png", dpi=160)
    plt.close(figure)
    figure, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(
        np.array(best["summary"]["validation"]["confusion_matrix"]), display_labels=["Ham (0)", "Spam (1)"],
    ).plot(ax=ax, colorbar=False, cmap="Blues")
    ax.set_title("Selected LR: validation confusion matrix")
    figure.tight_layout()
    figure.savefig(figures / "confusion_matrix.png", dpi=160)
    plt.close(figure)
    feature_rows = comparison.loc[comparison["stage"].isin(["baseline", "feature_engineering"])]
    ax = feature_rows.set_index("feature")["f1_spam"].plot.bar(
        rot=0, ylim=(0, 1), figsize=(8, 4), title="Feature comparison: fixed LR parameters",
    )
    ax.set_ylabel("Validation F1: spam")
    ax.bar_label(ax.containers[0], fmt="%.4f")
    ax.figure.tight_layout()
    ax.figure.savefig(figures / "feature_comparison.png", dpi=160)
    plt.close(ax.figure)


def run_experiments(clean_splits, manifest, output_root=None):
    """Chạy lịch thử cố định; không truy cập tập test, không chọn epoch trung gian."""
    splits = {name: clean_splits[name] for name in ("train", "validation")}
    for name, frame in splits.items():
        if frame.empty or not {"text", "clean_text", "spam"}.issubset(frame.columns):
            raise ValueError(f"{name}: missing data/columns")
        if (not frame["clean_text"].map(lambda text: isinstance(text, str) and bool(text.strip())).all()
                or frame["clean_text"].duplicated().any()):
            raise ValueError(f"{name}: empty or duplicate cleaned content")
    if set(splits["train"]["clean_text"]) & set(splits["validation"]["clean_text"]):
        raise ValueError("Cross-split duplicates remain; stop training")
    if output_root is None:
        output_root = Path(__file__).resolve().parent.parent / "reports" / "history"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    directory = Path(output_root) / f"{stamp}_logistic_regression"
    directory.mkdir(parents=True, exist_ok=False)
    rows = []
    best = None
    selected_matrices = None
    selected_baseline = None
    for feature in FEATURES:
        scaler = None
        if feature == "unigram_extra":
            vectorizer, scaler, matrices = build_engineered_features(splits)
        else:
            vectorizer, matrices = build_features(splits, ngram_range=(1, 2) if feature == "bigram" else (1, 1))
        candidate = _trial(
            splits, manifest, feature, vectorizer, scaler, matrices, dict(BASELINE_PARAMETERS),
            "baseline" if feature == "unigram" else "feature_engineering", directory, len(rows),
        )
        rows.append(candidate["row"])
        if best is None or _rank(candidate["row"]) < _rank(best["row"]):
            best = candidate
            selected_matrices = matrices
            selected_baseline = candidate
    artifact = selected_baseline["artifact"]
    for learning_rate, l2, epochs in product(
        TUNING_GRID["learning_rate"], TUNING_GRID["l2"], TUNING_GRID["epochs"],
    ):
        parameters = {**BASELINE_PARAMETERS, "learning_rate": learning_rate, "l2": l2, "epochs": epochs}
        if parameters == BASELINE_PARAMETERS:
            continue
        candidate = _trial(
            splits, manifest, artifact["feature"], artifact["vectorizer"], artifact["scaler"],
            selected_matrices, parameters, "tuning", directory, len(rows),
        )
        rows.append(candidate["row"])
        if _rank(candidate["row"]) < _rank(best["row"]):
            best = candidate
    comparison = pd.DataFrame(rows)
    comparison.to_csv(directory / "comparison.csv", index=False)
    selection = {
        "selected": best["row"], "feature_selection_run_id": selected_baseline["row"]["run_id"],
        "policy": "validation F1, precision, fewer columns, fewer epochs, original trial order",
        "threshold": 0.5, "test_evaluated": False,
    }
    (directory / "selection.json").write_text(
        json.dumps(selection, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    best["artifact"]["run_id"] = best["row"]["run_id"]
    joblib.dump(best["artifact"], directory / "best_model.joblib")
    _save_figures(directory, comparison, best)
    return {"directory": directory, "comparison": comparison, "selection": selection}


def main():
    root = Path(__file__).resolve().parent.parent
    manifest = json.loads((root / "reports" / "eda" / "data_audit.json").read_text(encoding="utf-8"))
    splits = {}
    for name in ("train", "validation"):
        path = root / "datasets" / f"{name}.csv"
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != manifest["split_sha256"][name]:
            raise ValueError(f"{name} checksum differs from data audit; regenerate data preparation first")
        splits[name] = preprocess(pd.read_csv(path))
    result = run_experiments(splits, manifest)
    print(f"LR artifacts: {result['directory']}")
    print(result["selection"])


if __name__ == "__main__":
    main()
