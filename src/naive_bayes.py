"""Multinomial Naive Bayes nhị phân from scratch, hỗ trợ ma trận TF-IDF thưa."""
from numbers import Real

import numpy as np
from scipy.sparse import csr_matrix, issparse


def _validate_matrix(X):
    X = csr_matrix(X, dtype=np.float64) if issparse(X) else np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or not all(X.shape):
        raise ValueError("X must be a nonempty 2D matrix")
    values = X.data if issparse(X) else X
    if not np.isfinite(values).all():
        raise ValueError("X contains NaN")
    if (values < 0).any():
        raise ValueError("X must be nonnegative for Multinomial Naive Bayes")
    return X


def _logsumexp(scores):
    max_scores = np.max(scores, axis=1, keepdims=True)
    return max_scores + np.log(np.sum(np.exp(scores - max_scores), axis=1, keepdims=True))


class MultinomialNaiveBayes:
    """Multinomial Naive Bayes với Laplace smoothing; nhãn 0/1."""

    def __init__(self, alpha=1.0):
        if isinstance(alpha, bool) or not isinstance(alpha, Real) or not np.isfinite(alpha) or alpha <= 0:
            raise ValueError("alpha must be a finite positive number")
        self.alpha = float(alpha)
        self._fitted = False

    def fit(self, X, y):
        X = _validate_matrix(X)
        y = np.asarray(y)
        if (y.ndim != 1 or len(y) != X.shape[0] or not np.isin(y, [0, 1]).all()
                or set(np.unique(y)) != {0, 1}):
            raise ValueError("y must match X rows and contain both binary labels 0 and 1")

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X.shape[1]
        self.class_count_ = np.array([(y == 0).sum(), (y == 1).sum()], dtype=np.float64)
        self.class_log_prior_ = np.log(self.class_count_ / len(y))

        self.feature_count_ = np.vstack([
            np.asarray(X[y == 0].sum(axis=0)).ravel(),
            np.asarray(X[y == 1].sum(axis=0)).ravel(),
        ])
        smoothed_fc = self.feature_count_ + self.alpha
        smoothed_cc = self.feature_count_.sum(axis=1, keepdims=True) + self.alpha * self.n_features_in_
        self.feature_log_prob_ = np.log(smoothed_fc) - np.log(smoothed_cc)
        self._fitted = True
        return self

    def _joint_log_likelihood(self, X):
        if not self._fitted:
            raise RuntimeError("Fit the model successfully before prediction")
        X = _validate_matrix(X)
        if X.shape[1] != self.n_features_in_:
            raise ValueError("X feature count differs from training")
        scores = np.asarray(X @ self.feature_log_prob_.T) + self.class_log_prior_
        if not np.isfinite(scores).all():
            raise FloatingPointError("Nonfinite prediction score")
        return scores

    def predict_log_proba(self, X):
        jll = self._joint_log_likelihood(X)
        return jll - _logsumexp(jll)

    def predict_proba(self, X):
        return np.exp(self.predict_log_proba(X))

    def predict(self, X):
        jll = self._joint_log_likelihood(X)
        return self.classes_[np.argmax(jll, axis=1)]
