import time

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.naive_bayes import MultinomialNB


def evaluate_run(model, name, X_train, y_train, X_val, y_val):
    """Fit a classifier on train and return train/validation metrics."""
    t0 = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - t0
    y_train_pred = model.predict(X_train)
    y_val_pred = model.predict(X_val)
    return {
        "run": name,
        "alpha": model.alpha,
        "train_samples": X_train.shape[0],
        "val_samples": X_val.shape[0],
        "train_time_s": round(train_time, 4),
        "train_f1_spam": round(f1_score(y_train, y_train_pred, pos_label=1, zero_division=0), 4),
        "val_accuracy": round(accuracy_score(y_val, y_val_pred), 4),
        "val_precision_spam": round(precision_score(y_val, y_val_pred, pos_label=1, zero_division=0), 4),
        "val_recall_spam": round(recall_score(y_val, y_val_pred, pos_label=1, zero_division=0), 4),
        "val_f1_spam": round(f1_score(y_val, y_val_pred, pos_label=1, zero_division=0), 4),
    }


def train_and_tune_nb(X_train, y_train, X_val, y_val, alphas=(0.01, 0.05, 0.1, 0.2, 0.5, 2.0, 5.0)):
    """Train baseline MultinomialNB (alpha=1.0), tune alpha on validation, and return (baseline, best, history_df)."""
    baseline = MultinomialNB(alpha=1.0)
    history = [evaluate_run(baseline, "Baseline (alpha=1.0)", X_train, y_train, X_val, y_val)]

    best_model, best_row = baseline, history[0]
    for alpha in alphas:
        candidate = MultinomialNB(alpha=alpha)
        row = evaluate_run(candidate, f"Tuning (alpha={alpha})", X_train, y_train, X_val, y_val)
        history.append(row)
        if row["val_f1_spam"] > best_row["val_f1_spam"]:
            best_model, best_row = candidate, row

    return baseline, best_model, pd.DataFrame(history)


def evaluate_models(models, X_val, y_val):
    """Print classification_report and confusion_matrix [0, 1] for each (label, model) pair."""
    for label, model in models:
        preds = model.predict(X_val)
        print(f"=== {label} ===")
        print(classification_report(y_val, preds, target_names=["ham (0)", "spam (1)"], digits=4, zero_division=0))
        print("Confusion matrix [0, 1]:\n", confusion_matrix(y_val, preds, labels=[0, 1]), "\n")
