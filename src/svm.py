"""Linear SVM from scratch (subgradient descent). Chạy từ gốc repo: python -m src.svm
Chỉ dùng train và validation; không đọc test."""
import csv
import itertools
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.metrics import f1_score

from src.features import build_engineered_features, build_features
from src.preprocessing import preprocess
from src.training import TrainingRun


def loss_grad(w, b, X, y, C, n_total):
    """J = lam/2 ||w||^2 + mean(hinge), lam = 1/(C*n); y thuộc {-1,+1}."""
    lam = 1.0 / (C * n_total)
    margin = y * (X @ w + b)
    loss = 0.5 * lam * np.sum(w * w) + np.maximum(0, 1 - margin).mean()
    coef = np.where(margin < 1, -y, 0.0) / len(y)
    return loss, lam * w + X.T @ coef, coef.sum()


def check_loss_gradient(X, y, C=1.0, eps=1e-6):
    X, y = X[:40], y[:40]
    rng = np.random.default_rng(0)
    while True:                                   # tránh điểm gãy margin = 1
        w, b = rng.normal(scale=0.1, size=X.shape[1]), 0.1
        if np.all(np.abs(1 - y * (X @ w + b)) > 1e-4):
            break
    loss, gw, gb = loss_grad(w, b, X, y, C, len(y))
    slow = sum(max(0, 1 - yi * s) for yi, s in zip(y, X @ w + b)) / len(y) + 0.5 / (C * len(y)) * sum(w * w)
    assert np.isclose(loss, slow), "Loss sai"
    available = np.unique(X.indices)
    cols = rng.choice(available, min(100, len(available)), replace=False)
    num, ana = [], []
    for j in cols:
        e = np.zeros_like(w)
        e[j] = eps
        num.append((loss_grad(w + e, b, X, y, C, len(y))[0] - loss_grad(w - e, b, X, y, C, len(y))[0]) / (2 * eps))
        ana.append(gw[j])
    num.append((loss_grad(w, b + eps, X, y, C, len(y))[0] - loss_grad(w, b - eps, X, y, C, len(y))[0]) / (2 * eps))
    ana.append(gb)
    num, ana = np.array(num), np.array(ana)
    scale = np.linalg.norm(num) + np.linalg.norm(ana)
    error = np.linalg.norm(num - ana) / scale if scale else 0.0
    assert error < 1e-5, f"Gradient sai: {error}"
    return error


def train(X, y, C, lr, epochs, batch=64, seed=42, on_epoch=None):
    n = X.shape[0]
    w, b = np.zeros(X.shape[1]), 0.0
    rng = np.random.default_rng(seed)
    for epoch in range(1, epochs + 1):
        eta = lr / np.sqrt(epoch)
        order = rng.permutation(n)
        for start in range(0, n, batch):
            i = order[start:start + batch]
            _, gw, gb = loss_grad(w, b, X[i], y[i], C, n)
            w -= eta * gw
            b -= eta * gb
        if not np.isfinite(w).all() or not np.isfinite(b):
            raise FloatingPointError("Nonfinite SVM state; check input scale and learning rate")
        if on_epoch:
            on_epoch(epoch, w, b, loss_grad(w, b, X, y, C, n)[0])
    return w, b


def f1(y01, score):
    return float(f1_score(y01, (score >= 0).astype(int)))


def main():
    root = Path(__file__).resolve().parent.parent
    splits = {k: preprocess(pd.read_csv(root / "datasets" / f"{k}.csv")) for k in ("train", "validation")}
    feature_sets = {"tfidf": build_features(splits)[1],
                    "tfidf_extra": build_engineered_features(splits)[2]}
    y_train = splits["train"]["spam"].to_numpy()
    y_val = splits["validation"]["spam"].to_numpy()
    y = np.where(y_train == 1, 1.0, -1.0)
    for name, m in feature_sets.items():
        print(f"{name}: sai số gradient {check_loss_gradient(m['train'], y):.1e}")

    results = []

    def run(kind, features, C, lr, epochs):
        Xtr, Xva = feature_sets[features]["train"], feature_sets[features]["validation"]
        config = {"model": "linear_svm", "seed": 42, "features": features, "data": "train/validation",
                  "parameters": {"C": C, "lr": lr, "epochs": epochs, "batch": 64}}
        with TrainingRun(config) as log:
            def on_epoch(epoch, w, b, loss):
                score = f1(y_val, Xva @ w + b)
                log.log_epoch(epoch, float(loss), score)
                if epoch in (10, 20, epochs):     # tune số epoch trong một lần train
                    results.append(dict(kind=kind, features=features, C=C, lr=lr, epochs=epoch,
                                        loss=float(loss), val_f1=score, w=w.copy(), b=b))
            w, b = train(Xtr, y, C, lr, epochs, on_epoch=on_epoch)
            log.record_validation(y_val, (Xva @ w + b >= 0).astype(int))

    run("baseline", "tfidf", C=1.0, lr=1.0, epochs=20)
    baseline = results[-1]
    for features, C, lr in itertools.product(feature_sets, [0.1, 1, 10, 100], [0.1, 1, 10, 30, 100]):
        run("tune", features, C, lr, 50)

    ranked = sorted(results, key=lambda r: -r["val_f1"])
    best = ranked[0]
    members = list({(r["features"], r["C"], r["lr"]): r for r in ranked[::-1]}.values())
    members.sort(key=lambda r: -r["val_f1"])

    def score(r, split):
        return feature_sets[r["features"]][split] @ r["w"] + r["b"]

    ens = {k: f1(y_val, sum(score(r, "validation") / score(r, "train").std() for r in members[:k]) / k)
           for k in (3, 5, 7)}
    k = max(ens, key=ens.get)

    out = root / "reports" / "history" / "svm_search"
    out.mkdir(parents=True, exist_ok=True)
    fields = ["kind", "features", "C", "lr", "epochs", "loss", "val_f1"]
    with open(out / "experiments.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ranked)
    show = lambda r: {x: r[x] for x in fields}
    print("Baseline:", show(baseline))
    print("Tốt nhất đơn:", show(best))
    for name in feature_sets:
        print("Tốt nhất theo", name, show(next(r for r in ranked if r["features"] == name)))
    print("Ensemble:", ens)
    print("Chốt:", f"ensemble top-{k}" if ens[k] > best["val_f1"] else "model đơn")


class LinearSVMModel:
    """Giao diện fit/predict, nhãn 0/1."""

    def __init__(self, C=1, lr=10, epochs=50):
        for name, value in (("C", C), ("lr", lr)):
            if isinstance(value, bool) or not isinstance(value, Real) or not np.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if isinstance(epochs, bool) or not isinstance(epochs, Integral) or epochs < 1:
            raise ValueError("epochs must be a positive integer")
        self.params = {"C": C, "lr": lr, "epochs": epochs}
        self._fitted = False

    def fit(self, X, y, on_epoch=None):
        X = csr_matrix(X, dtype=float)
        y = np.asarray(y)
        if (not all(X.shape) or not np.isfinite(X.data).all() or y.ndim != 1
                or len(y) != X.shape[0] or not np.isin(y, [0, 1]).all()
                or set(np.unique(y)) != {0, 1}):
            raise ValueError("Expected finite nonempty X and matching labels containing both 0 and 1")
        if on_epoch is not None and not callable(on_epoch):
            raise ValueError("on_epoch must be callable")
        y_signed = np.where(y == 1, 1.0, -1.0)
        self.n_features_in_ = X.shape[1]
        self._fitted = True

        def callback(epoch, w, b, loss):
            self.w, self.b = w, b
            if on_epoch is not None:
                on_epoch(epoch, float(loss))

        try:
            self.w, self.b = train(X, y_signed, on_epoch=callback, **self.params)
        except Exception:
            self._fitted = False
            raise
        return self

    def decision_function(self, X):
        if not self._fitted:
            raise RuntimeError("Fit SVM successfully before prediction")
        X = csr_matrix(X, dtype=float)
        if not all(X.shape) or X.shape[1] != self.n_features_in_ or not np.isfinite(X.data).all():
            raise ValueError("Invalid prediction matrix or feature count")
        scores = np.asarray(X @ self.w).ravel() + self.b
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite SVM prediction score")
        return scores

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


if __name__ == "__main__":
    main()
