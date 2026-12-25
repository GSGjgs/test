"""Evaluation helpers shared by all detectors."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, roc_curve


def tpr_at_fpr(y_true, scores, fpr_target: float = 0.05) -> float:
    """TPR at the operating point where FPR <= fpr_target (linear interpolation on ROC)."""
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    fpr, tpr, _ = roc_curve(y_true, scores)
    # conservative: last point with fpr <= target
    idx = np.where(fpr <= fpr_target + 1e-12)[0]
    if len(idx) == 0:
        return 0.0
    return float(tpr[idx[-1]])


def threshold_at_fpr(human_scores, fpr_target: float = 0.05) -> float:
    """Threshold t such that P(score > t | human) <= fpr_target (empirical quantile)."""
    hs = np.sort(np.asarray(human_scores, dtype=float))
    if len(hs) == 0:
        return float("nan")
    # allow (fpr_target * n) human texts to exceed the threshold
    k = int(np.floor(fpr_target * len(hs)))
    if k <= 0:
        return float(hs[-1] + 1e-9)
    return float(hs[-k - 1])


def bootstrap_auc_ci(y_true, scores, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        vals.append(roc_auc_score(y_true[idx], scores[idx]))
    if not vals:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def eval_binary(y_true, scores, threshold: float, score_name: str = "score") -> dict:
    y_true = np.asarray(y_true)
    scores = np.asarray(scores, dtype=float)
    pred = (scores > threshold).astype(int)
    lo, hi = bootstrap_auc_ci(y_true, scores)
    return {
        f"auc_{score_name}": float(roc_auc_score(y_true, scores)),
        "auc_ci95": [lo, hi],
        f"tpr_at_fpr5_{score_name}": tpr_at_fpr(y_true, scores, 0.05),
        f"tpr_at_fpr1_{score_name}": tpr_at_fpr(y_true, scores, 0.01),
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "fpr": float((pred[y_true == 0] == 1).mean()) if (y_true == 0).any() else float("nan"),
        "fnr": float((pred[y_true == 1] == 0).mean()) if (y_true == 1).any() else float("nan"),
    }


def bootstrap_mean_ci(x, n_boot: int = 1000, seed: int = 42, alpha: float = 0.05):
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = [rng.choice(x, size=len(x), replace=True).mean() for _ in range(n_boot)]
    return float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))
