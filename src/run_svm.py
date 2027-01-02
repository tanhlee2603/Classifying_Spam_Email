"""Baseline + tuning + chạy chốt SVM. Chạy từ gốc repo: python -m src.run_svm"""
import itertools
from pathlib import Path

import numpy as np
import pandas as pd

from src.features import build_features
from src.preprocessing import preprocess
from src.svm import check_loss_gradient, f1, train
from src.training import TrainingRun


def main():
    root = Path(__file__).resolve().parent.parent
    splits = {k: preprocess(pd.read_csv(root / "datasets" / f"{k}.csv")) for k in ("train", "validation")}
    X = build_features(splits)[1]                      # fit trên train; không đọc test
    y = np.where(splits["train"]["spam"] == 1, 1.0, -1.0)
    y_val = splits["validation"]["spam"].to_numpy()
    print(f"Kiểm tra loss đạt, sai số gradient: {check_loss_gradient(X['train'], y):.1e}")

    def run(C, lr, epochs):
        config = {"model": "linear_svm", "seed": 42, "features": "tfidf", "data": "train/validation",
                  "parameters": {"C": C, "lr": lr, "epochs": epochs, "batch": 64}}
        with TrainingRun(config) as log:
            def on_epoch(epoch, w, b, loss):
                log.log_epoch(epoch, float(loss), f1(y_val, X["validation"] @ w + b))

            w, b = train(X["train"], y, C, lr, epochs, on_epoch=on_epoch)
            score = X["validation"] @ w + b
            log.record_validation(y_val, (score >= 0).astype(int))
        result = f1(y_val, score)
        print(f"C={C} lr={lr} epochs={epochs}  F1={result:.4f}  {log.directory.name}")
        return result

    print("Baseline");  run(1, 1, 20)
    print("Tuning")
    grid = list(itertools.product([0.1, 1, 10, 100], [1, 10, 30]))
    scores = [run(C, lr, 50) for C, lr in grid]
    C, lr = grid[int(np.argmax(scores))]
    print("Chạy chốt");  run(C, lr, 50)


if __name__ == "__main__":
    main()
