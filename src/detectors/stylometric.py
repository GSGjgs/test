"""Detector 1: interpretable stylometric classifier (Logistic Regression / HGBDT).

Trained ONLY on the HC3 train split (question-level split, no leakage).
Threshold is calibrated on the dev split at a target false-positive rate (5%).
"""
from __future__ import annotations

import json
from collections import defaultdict

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..common import DATA_PROC, RESULTS, SEED, read_jsonl, write_json, write_jsonl
from ..features import FEATURE_GROUPS, FEATURE_NAMES, feature_vector
from ..metrics import eval_binary, threshold_at_fpr

MODEL_DIR = RESULTS / "models"
NAME = "stylometric"


def featurize(rows: list[dict]) -> np.ndarray:
    return np.asarray([feature_vector(r["text"]) for r in rows], dtype=float)


def load_split(split: str) -> list[dict]:
    return read_jsonl(DATA_PROC / f"dataset_{split}.jsonl")


def load_xy(split: str):
    rows = load_split(split)
    y = np.asarray([r["label"] for r in rows], dtype=int)
    return rows, featurize(rows), y


def build_lr(C: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("lr", LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=SEED)),
        ]
    )


def train_and_evaluate() -> dict:
    train_rows, Xtr, ytr = load_xy("train")
    dev_rows, Xdev, ydev = load_xy("dev")
    test_rows, Xte, yte = load_xy("test")

    # --- LR with dev-AUC model selection over C ---
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        m = build_lr(C)
        m.fit(Xtr, ytr)
        auc = roc_auc_score(ydev, m.predict_proba(Xdev)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, m)
    dev_auc, best_C, lr = best

    # --- Gradient-boosted trees (upper bound on handcrafted features) ---
    gbdt = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.05, max_depth=None, l2_regularization=1.0, random_state=SEED
    )
    gbdt.fit(Xtr, ytr)

    # --- thresholds calibrated on dev at 5% / 1% FPR ---
    dev_lr = lr.predict_proba(Xdev)[:, 1]
    dev_gb = gbdt.predict_proba(Xdev)[:, 1]
    thr = {
        "lr_fpr5": threshold_at_fpr(dev_lr[ydev == 0], 0.05),
        "lr_fpr1": threshold_at_fpr(dev_lr[ydev == 0], 0.01),
        "gbdt_fpr5": threshold_at_fpr(dev_gb[ydev == 0], 0.05),
        "gbdt_fpr1": threshold_at_fpr(dev_gb[ydev == 0], 0.01),
    }

    test_lr = lr.predict_proba(Xte)[:, 1]
    test_gb = gbdt.predict_proba(Xte)[:, 1]
    metrics = {
        "model": "LogisticRegression(StandardScaler)",
        "best_C": best_C,
        "dev_auc_lr": float(dev_auc),
        "dev_auc_gbdt": float(roc_auc_score(ydev, dev_gb)),
        "thresholds": {k: float(v) for k, v in thr.items()},
        "test_lr_at_fpr5": eval_binary(yte, test_lr, thr["lr_fpr5"], "lr"),
        "test_lr_at_fpr1": eval_binary(yte, test_lr, thr["lr_fpr1"], "lr"),
        "test_gbdt_at_fpr5": eval_binary(yte, test_gb, thr["gbdt_fpr5"], "gbdt"),
        "n_train": len(ytr),
        "n_dev": len(ydev),
        "n_test": len(yte),
    }

    # --- per-domain error analysis on test ---
    by_src = defaultdict(list)
    for r, s in zip(test_rows, test_lr):
        by_src[r["source"]].append((r["label"], s))
    domain = {}
    for src, pairs in sorted(by_src.items()):
        h = [s for y, s in pairs if y == 0]
        a = [s for y, s in pairs if y == 1]
        domain[src] = {
            "n_human": len(h),
            "n_ai": len(a),
            "human_mean_score": float(np.mean(h)) if h else None,
            "ai_mean_score": float(np.mean(a)) if a else None,
            "fpr_at_fpr5_thr": float(np.mean(np.array(h) > thr["lr_fpr5"])) if h else None,
            "tpr_at_fpr5_thr": float(np.mean(np.array(a) > thr["lr_fpr5"])) if a else None,
        }
    metrics["domain_test"] = domain

    # --- interpretability: standardized coefficients ---
    scaler: StandardScaler = lr.named_steps["scaler"]
    coef = lr.named_steps["lr"].coef_[0]
    coef_map = {n: float(c) for n, c in zip(FEATURE_NAMES, coef)}
    top = sorted(coef_map.items(), key=lambda kv: -abs(kv[1]))
    metrics["top_features"] = [{"feature": n, "coef_std": c} for n, c in top[:15]]
    metrics["group_contributions"] = {
        g: float(sum(coef_map[n] for n in names)) for g, names in FEATURE_GROUPS.items()
    }
    # Feature means by class (train) for reporting
    means = {}
    for n, j in zip(FEATURE_NAMES, range(len(FEATURE_NAMES))):
        means[n] = {"human": float(Xtr[ytr == 0, j].mean()), "ai": float(Xtr[ytr == 1, j].mean()), "coef_std": coef_map[n]}
    write_json(RESULTS / f"{NAME}_feature_stats.json", {"coef": coef_map, "means": means, "top_features": top})

    # --- save predictions ---
    pred_rows = []
    for split, rows, s_lr in (("dev", dev_rows, dev_lr), ("test", test_rows, test_lr)):
        g_scores = gbdt.predict_proba(featurize(rows))[:, 1]
        for r, a, b in zip(rows, s_lr, g_scores):
            pred_rows.append(
                {
                    "id": r["id"],
                    "pair_id": r["pair_id"],
                    "source": r["source"],
                    "split": split,
                    "label": r["label"],
                    "score_lr": float(a),
                    "score_gbdt": float(b),
                }
            )
    write_jsonl(RESULTS / f"{NAME}_predictions.jsonl", pred_rows)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump({"lr": lr, "gbdt": gbdt, "thresholds": thr, "features": FEATURE_NAMES}, MODEL_DIR / "stylometric.joblib")
    write_json(RESULTS / f"{NAME}_metrics.json", metrics)
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("domain_test",)}, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
