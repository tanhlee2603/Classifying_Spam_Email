"""Logistic Regression nhị phân: mini-batch gradient descent, hỗ trợ TF-IDF thưa."""
from numbers import Integral, Real

import numpy as np
from scipy.sparse import csr_matrix, issparse


def _sigmoid(scores):
    result = np.empty_like(scores, dtype=np.float64)
    positive = scores >= 0
    result[positive] = 1 / (1 + np.exp(-scores[positive]))
    exp_scores = np.exp(scores[~positive])
    result[~positive] = exp_scores / (1 + exp_scores)
    return result


def _loss_gradient(X, y, weights, bias, l2):
    scores = np.asarray(X @ weights).ravel() + bias
    # logaddexp và sigmoid phân nhánh tránh overflow khi score có độ lớn cao.
    loss = np.mean(np.logaddexp(0, scores) - y * scores) + l2 * np.sum(weights * weights) / 2
    errors = _sigmoid(scores) - y
    gradient = np.asarray(X.T @ errors).ravel() / len(y) + l2 * weights
    return float(loss), gradient, float(errors.mean())


def _matrix(X):
    X = csr_matrix(X, dtype=np.float64) if issparse(X) else np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError("X must be a nonempty 2D matrix")
    values = X.data if issparse(X) else X
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN or infinity")
    return X


class LogisticRegressionScratch:
    """Mean BCE + l2/2 * ||w||²; bias không regularize, ngưỡng spam là 0.5."""

    def __init__(self, learning_rate=1.0, epochs=200, batch_size=128, l2=0.0001, random_state=42):
        for name, value in (("learning_rate", learning_rate), ("l2", l2)):
            if not isinstance(value, Real) or not np.isfinite(value):
                raise ValueError(f"{name} must be a finite number")
        if learning_rate <= 0 or l2 < 0:
            raise ValueError("learning_rate must be positive and l2 nonnegative")
        for name, value in (("epochs", epochs), ("batch_size", batch_size)):
            if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(random_state, bool) or not isinstance(random_state, Integral) or random_state < 0:
            raise ValueError("random_state must be a nonnegative integer")
        self.learning_rate = learning_rate
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.random_state = random_state
        self._fitted = False

    def fit(self, X, y, on_epoch=None):
        X = _matrix(X)
        y = np.asarray(y)
        if (y.ndim != 1 or len(y) != X.shape[0] or not np.isin(y, [0, 1]).all()
                or set(np.unique(y)) != {0, 1}):
            raise ValueError("y must match X rows and contain both binary labels 0 and 1")
        if on_epoch is not None and not callable(on_epoch):
            raise ValueError("on_epoch must be callable")
        y = y.astype(np.float64)
        self.coef_ = np.zeros(X.shape[1], dtype=np.float64)
        self.intercept_ = 0.0
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.loss_curve_ = []
        self.n_iter_ = 0
        self._fitted = True
        rng = np.random.default_rng(self.random_state)
        try:
            for epoch in range(1, self.epochs + 1):
                indices = rng.permutation(len(y))
                for start in range(0, len(y), self.batch_size):
                    batch = indices[start:start + self.batch_size]
                    _, gradient, bias_gradient = _loss_gradient(
                        X[batch], y[batch], self.coef_, self.intercept_, self.l2,
                    )
                    self.coef_ -= self.learning_rate * gradient
                    self.intercept_ -= self.learning_rate * bias_gradient
                loss, _, _ = _loss_gradient(X, y, self.coef_, self.intercept_, self.l2)
                if (not np.isfinite(loss) or not np.isfinite(self.coef_).all()
                        or not np.isfinite(self.intercept_)):
                    raise FloatingPointError("Nonfinite training state; check input scale and learning rate")
                self.loss_curve_.append(loss)
                self.n_iter_ = epoch
                if on_epoch is not None:
                    on_epoch(epoch, loss)
        except Exception:
            self._fitted = False
            raise
        return self

    def decision_function(self, X):
        if not self._fitted:
            raise RuntimeError("Fit the model successfully before prediction")
        X = _matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X feature count differs from training")
        scores = np.asarray(X @ self.coef_).ravel() + self.intercept_
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite prediction score")
        return scores

    def predict_proba(self, X):
        spam = _sigmoid(self.decision_function(X))
        return np.column_stack((1 - spam, spam))

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)
