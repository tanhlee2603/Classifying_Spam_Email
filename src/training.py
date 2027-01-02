"""Lưu thí nghiệm train/validation; dùng chung cho ba mô hình from scratch."""
import csv
import json
import logging
import math
import platform
import time
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support


class TrainingRun:
    """Một thư mục riêng cho mỗi lần thử; không train hoặc chọn mô hình thay caller."""

    def __init__(self, config, output_root=None):
        required = {"model", "parameters", "seed", "features", "data"}
        if required - config.keys():
            raise ValueError(f"Missing config fields: {sorted(required - config.keys())}")
        if config["model"] not in {"naive_bayes", "logistic_regression", "linear_svm"}:
            raise ValueError("Unknown model name")
        self.config_json = json.dumps(config, ensure_ascii=False, indent=2, allow_nan=False)
        if output_root is None:
            output_root = Path(__file__).resolve().parent.parent / "reports" / "history"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        self.directory = Path(output_root) / f"{stamp}_{config['model']}"
        self.summary = {"model": config["model"], "status": "running"}
        self.last_epoch = 0

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        (self.directory / "config.json").write_text(self.config_json + "\n", encoding="utf-8")
        environment = {
            "python": platform.python_version(), "platform": platform.platform(),
            "packages": {name: version(name) for name in ("numpy", "scipy", "scikit-learn", "pandas")},
        }
        (self.directory / "environment.json").write_text(
            json.dumps(environment, indent=2) + "\n", encoding="utf-8",
        )
        self.logger = logging.getLogger(f"training.{self.directory.name}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        self.handler = logging.FileHandler(self.directory / "training.log", encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
        self.logger.addHandler(self.handler)
        self.started = time.perf_counter()
        self.logger.info("Run started")
        return self

    def log_epoch(self, epoch, train_loss, validation_f1=None):
        """Gọi cuối mỗi epoch của LR/SVM; không cần gọi cho Naive Bayes."""
        if not isinstance(epoch, int) or epoch <= self.last_epoch:
            raise ValueError("epoch must be a positive, increasing integer")
        if not math.isfinite(train_loss) or train_loss < 0:
            raise ValueError("train_loss must be finite and nonnegative")
        if validation_f1 is not None and not (0 <= validation_f1 <= 1):
            raise ValueError("validation_f1 must be between 0 and 1")
        path = self.directory / "history.csv"
        row = {
            "epoch": epoch, "train_loss": float(train_loss),
            "validation_f1": validation_f1,
            "elapsed_s": time.perf_counter() - self.started,
        }
        needs_header = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            if needs_header:
                writer.writeheader()
            writer.writerow(row)
        self.last_epoch = epoch
        self.logger.info("Epoch %s train_loss=%.8g validation_f1=%s", epoch, train_loss, validation_f1)

    def record_validation(self, y_true, y_pred):
        """Chỉ truyền nhãn validation; không dùng test trong giai đoạn phát triển."""
        y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
        if (y_true.ndim != 1 or y_pred.shape != y_true.shape or not y_true.size
                or not np.isin(y_true, [0, 1]).all() or not np.isin(y_pred, [0, 1]).all()):
            raise ValueError("Expected matching, nonempty 1D binary labels")
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="binary", pos_label=1, zero_division=0,
        )
        self.summary["validation"] = {
            "samples": len(y_true), "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision_spam": float(precision), "recall_spam": float(recall),
            "f1_spam": float(f1), "label_order": [0, 1],
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        }
        self.logger.info("Validation recorded; f1_spam=%.8g", f1)

    def __exit__(self, exc_type, exc_value, traceback):
        self.summary["status"] = "failed" if exc_type else "completed"
        self.summary["total_time_s"] = time.perf_counter() - self.started
        if exc_type:
            self.summary["error_type"] = exc_type.__name__
            self.logger.error("Run failed", exc_info=(exc_type, exc_value, traceback))
        else:
            self.logger.info("Run completed")
        try:
            (self.directory / "summary.json").write_text(
                json.dumps(self.summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        finally:
            self.handler.close()
            self.logger.removeHandler(self.handler)
        return False


def measure_prediction(predict, inputs, repeats=5):
    """Đo một batch cố định sau warm-up; trả predictions cuối và thời gian median."""
    samples = inputs.shape[0] if hasattr(inputs, "shape") else len(inputs)
    if samples <= 0 or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("Expected nonempty inputs and positive integer repeats")
    predict(inputs)
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        predictions = predict(inputs)
        durations.append(time.perf_counter() - started)
    seconds = float(np.median(durations))
    return predictions, {
        "batch_size": samples, "repeats": repeats, "warmup_calls": 1,
        "median_batch_s": seconds, "amortized_per_email_ms": seconds * 1000 / samples,
    }
