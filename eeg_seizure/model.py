"""A small MLP classifier implemented from scratch in NumPy.

Manual forward/backward passes, Adam optimiser, class-weighted binary
cross-entropy (ictal windows are the minority), feature standardisation
fitted on the training split only, and a numerical gradient check so the
backprop can be verified rather than trusted.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))


class StandardScaler:
    def fit(self, X: np.ndarray) -> "StandardScaler":
        self.mean_ = X.mean(axis=0)
        self.std_ = X.std(axis=0)
        self.std_[self.std_ < 1e-9] = 1.0
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mean_) / self.std_

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)


class MLP:
    """input -> hidden (tanh) -> hidden (tanh) -> logit."""

    def __init__(self, n_in: int, hidden: tuple[int, int] = (64, 32),
                 seed: int = 3, l2: float = 1e-4):
        rng = np.random.default_rng(seed)
        sizes = [n_in, hidden[0], hidden[1], 1]
        self.W = [rng.standard_normal((sizes[i], sizes[i + 1]))
                  * np.sqrt(2.0 / (sizes[i] + sizes[i + 1]))
                  for i in range(3)]
        self.b = [np.zeros(sizes[i + 1]) for i in range(3)]
        self.l2 = l2

    # -- forward ---------------------------------------------------------
    def _forward(self, X: np.ndarray):
        a = X
        activations = [X]
        pre = []
        for i in range(2):
            z = a @ self.W[i] + self.b[i]
            pre.append(z)
            a = np.tanh(z)
            activations.append(a)
        logit = (a @ self.W[2] + self.b[2]).ravel()
        return logit, activations, pre

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        logit, _, _ = self._forward(X)
        return sigmoid(logit)

    # -- loss + gradients --------------------------------------------------
    def loss_and_grads(self, X: np.ndarray, y: np.ndarray,
                       pos_weight: float = 1.0):
        n = len(y)
        logit, acts, _ = self._forward(X)
        p = sigmoid(logit)
        w = np.where(y == 1, pos_weight, 1.0)
        eps = 1e-12
        bce = -np.sum(w * (y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps))) / np.sum(w)
        reg = 0.5 * self.l2 * sum(float(np.sum(W ** 2)) for W in self.W)
        loss = bce + reg

        dlogit = w * (p - y) / np.sum(w)                 # (n,)
        grads_W: list[np.ndarray] = [None] * 3           # type: ignore[list-item]
        grads_b: list[np.ndarray] = [None] * 3           # type: ignore[list-item]
        da = dlogit[:, None] @ self.W[2].T
        grads_W[2] = acts[2].T @ dlogit[:, None] + self.l2 * self.W[2]
        grads_b[2] = np.array([dlogit.sum()])
        for i in (1, 0):
            dz = da * (1.0 - acts[i + 1] ** 2)           # tanh'
            grads_W[i] = acts[i].T @ dz + self.l2 * self.W[i]
            grads_b[i] = dz.sum(axis=0)
            if i > 0:
                da = dz @ self.W[i].T
        return loss, grads_W, grads_b

    def loss(self, X, y, pos_weight: float = 1.0) -> float:
        return self.loss_and_grads(X, y, pos_weight)[0]

    # -- training ----------------------------------------------------------
    def fit(self, X: np.ndarray, y: np.ndarray, epochs: int = 60,
            batch_size: int = 256, lr: float = 3e-3, seed: int = 5,
            pos_weight: float | None = None, verbose: bool = False) -> list[float]:
        if pos_weight is None:
            n_pos = max(int(y.sum()), 1)
            pos_weight = float((len(y) - n_pos) / n_pos)
        rng = np.random.default_rng(seed)
        mW = [np.zeros_like(W) for W in self.W]
        mb = [np.zeros_like(b) for b in self.b]
        vW = [np.zeros_like(W) for W in self.W]
        vb = [np.zeros_like(b) for b in self.b]
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0
        history: list[float] = []
        for epoch in range(epochs):
            order = rng.permutation(len(y))
            for start in range(0, len(y), batch_size):
                idx = order[start:start + batch_size]
                _, gW, gb = self.loss_and_grads(X[idx], y[idx], pos_weight)
                step += 1
                for i in range(3):
                    mW[i] = beta1 * mW[i] + (1 - beta1) * gW[i]
                    vW[i] = beta2 * vW[i] + (1 - beta2) * gW[i] ** 2
                    mb[i] = beta1 * mb[i] + (1 - beta1) * gb[i]
                    vb[i] = beta2 * vb[i] + (1 - beta2) * gb[i] ** 2
                    bc1 = 1 - beta1 ** step
                    bc2 = 1 - beta2 ** step
                    self.W[i] -= lr * (mW[i] / bc1) / (np.sqrt(vW[i] / bc2) + eps)
                    self.b[i] -= lr * (mb[i] / bc1) / (np.sqrt(vb[i] / bc2) + eps)
            history.append(self.loss(X, y, pos_weight))
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"epoch {epoch:3d}  loss {history[-1]:.4f}")
        return history


def gradient_check(model: MLP, X: np.ndarray, y: np.ndarray,
                   pos_weight: float = 2.0, eps: float = 1e-6,
                   n_checks: int = 24, seed: int = 0) -> float:
    """Max relative error between analytic and numerical gradients (sampled)."""
    rng = np.random.default_rng(seed)
    _, gW, gb = model.loss_and_grads(X, y, pos_weight)
    max_rel = 0.0
    for _ in range(n_checks):
        layer = int(rng.integers(0, 3))
        use_bias = bool(rng.integers(0, 2))
        param = model.b[layer] if use_bias else model.W[layer]
        grad = gb[layer] if use_bias else gW[layer]
        idx = tuple(int(rng.integers(0, s)) for s in param.shape)
        original = param[idx]
        param[idx] = original + eps
        loss_plus = model.loss(X, y, pos_weight)
        param[idx] = original - eps
        loss_minus = model.loss(X, y, pos_weight)
        param[idx] = original
        numeric = (loss_plus - loss_minus) / (2 * eps)
        analytic = grad[idx]
        denom = max(abs(numeric), abs(analytic), 1e-9)
        max_rel = max(max_rel, abs(numeric - analytic) / denom)
    return float(max_rel)


class BandPowerThresholdBaseline:
    """Classic baseline: alarm when mean log total power exceeds a threshold.

    The threshold is chosen on training data to maximise window F1, which is
    the fairest simple comparator for the learned model.
    """

    def __init__(self, feature_index: int):
        self.feature_index = feature_index
        self.threshold_: float | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BandPowerThresholdBaseline":
        scores = X[:, self.feature_index]
        candidates = np.quantile(scores, np.linspace(0.5, 0.995, 120))
        best_f1, best_t = -1.0, float(candidates[0])
        for t in candidates:
            pred = (scores > t).astype(int)
            tp = int(np.sum((pred == 1) & (y == 1)))
            fp = int(np.sum((pred == 1) & (y == 0)))
            fn = int(np.sum((pred == 0) & (y == 1)))
            f1 = 2 * tp / max(2 * tp + fp + fn, 1)
            if f1 > best_f1:
                best_f1, best_t = f1, float(t)
        self.threshold_ = best_t
        self.train_f1_ = best_f1
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        """Monotone score so ROC/AUC can be computed for the baseline too."""
        return X[:, self.feature_index]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return (self.score(X) > self.threshold_).astype(int)
