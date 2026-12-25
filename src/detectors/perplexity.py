"""Detector 2/3: perplexity + GLTR-style token statistics with GPT-2 Chinese.

Scores:
  * zero-shot perplexity score  = -mean NLL  (lower perplexity -> more AI-like)
  * GLTR-style score            = fraction of tokens in the model's top-10
  * supervised LM-feature LR    = logistic regression on NLL / rank / entropy / burstiness
Thresholds are calibrated on the dev split at 5% FPR (human texts above threshold).
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

from ..common import DATA_PROC, RESULTS, SEED, read_jsonl, write_json, write_jsonl
from ..metrics import eval_binary, threshold_at_fpr

NAME = "perplexity"
LM_FEATURES_PATH = RESULTS / "lm_features.jsonl"

_SUPERVISED_FEATURES = [
    "mean_nll",
    "std_nll",
    "token_nll_cv",
    "chunk_burstiness",
    "frac_top10",
    "frac_top100",
    "frac_top1000",
    "mean_log_rank",
    "mean_entropy",
    "log_n_tokens",
]

_worker_state: dict = {}


def _init_worker():
    import torch

    torch.set_num_threads(2)
    from ..lm import load_gpt2_zh

    tok, model = load_gpt2_zh()
    _worker_state["tok"], _worker_state["model"] = tok, model


def _score_chunk(rows: list[dict]) -> list[tuple[str, dict]]:
    from ..lm import lm_token_features

    out = []
    for r in rows:
        f = lm_token_features(r["text"], _worker_state["tok"], _worker_state["model"])
        out.append((r["id"], f))
    return out


def compute_lm_features(workers: int = 6, limit: int | None = None) -> list[dict]:
    rows = []
    for sp in ("train", "dev", "test"):
        rows.extend(read_jsonl(DATA_PROC / f"dataset_{sp}.jsonl"))
    if limit:
        rows = rows[:limit]
    # interleave so each chunk has a mix of splits/labels
    chunks = [rows[i::workers] for i in range(workers)]
    t0 = time.time()
    results: dict[str, dict] = {}
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
        futs = [ex.submit(_score_chunk, c) for c in chunks if c]
        for i, fut in enumerate(futs):
            for rid, feats in fut.result():
                results[rid] = feats
            print(f"worker {i+1}/{len(futs)} done, elapsed {time.time()-t0:.1f}s", flush=True)
    out = []
    for r in rows:
        f = results[r["id"]]
        f["log_n_tokens"] = float(np.log1p(f.get("n_tokens", 0)))
        out.append({"id": r["id"], "pair_id": r["pair_id"], "split": r["split"], "label": r["label"], "source": r["source"], **{k: v for k, v in f.items() if v is not None}})
    write_jsonl(LM_FEATURES_PATH, out)
    print(f"scored {len(out)} texts in {time.time()-t0:.1f}s -> {LM_FEATURES_PATH}")
    return out


def _matrix(rows: list[dict], cols: list[str]) -> np.ndarray:
    return np.asarray([[float(r.get(c, np.nan)) for c in cols] for r in rows], dtype=float)


def train_and_evaluate() -> dict:
    rows = read_jsonl(LM_FEATURES_PATH)
    tr = [r for r in rows if r["split"] == "train"]
    dv = [r for r in rows if r["split"] == "dev"]
    te = [r for r in rows if r["split"] == "test"]

    # ---- impute NaN (e.g. burstiness for very short texts) with train medians ----
    med = {}
    for c in _SUPERVISED_FEATURES:
        vals = np.array([r.get(c, np.nan) for r in tr], dtype=float)
        vals = vals[~np.isnan(vals)]
        med[c] = float(np.median(vals)) if len(vals) else 0.0
    for r in rows:
        for c in _SUPERVISED_FEATURES:
            if r.get(c) is None or (isinstance(r.get(c), float) and np.isnan(r.get(c))):
                r[c] = med[c]

    ytr = np.array([r["label"] for r in tr])
    ydv = np.array([r["label"] for r in dv])
    yte = np.array([r["label"] for r in te])

    # ---- zero-shot scores ----
    zs = {
        "zeroshot_neg_nll": lambda r: -float(r["mean_nll"]),
        "gltr_top10": lambda r: float(r["frac_top10"]),
        "neg_log_rank": lambda r: -float(r["mean_log_rank"]),
    }
    metrics: dict = {"n_train": len(tr), "n_dev": len(dv), "n_test": len(te), "feature_medians": med}
    preds: dict[str, dict] = {r["id"]: {} for r in rows}

    for name, fn in zs.items():
        s_tr = np.array([fn(r) for r in tr])
        s_dv = np.array([fn(r) for r in dv])
        s_te = np.array([fn(r) for r in te])
        t5 = threshold_at_fpr(s_dv[ydv == 0], 0.05)
        t1 = threshold_at_fpr(s_dv[ydv == 0], 0.01)
        metrics[name] = {
            "train_auc": float(roc_auc_score(ytr, s_tr)),
            "test": eval_binary(yte, s_te, t5, name),
            "test_at_fpr1": eval_binary(yte, s_te, t1, name),
        }
        for r, v in zip(rows, [fn(r) for r in rows]):
            preds[r["id"]][name] = float(v)

    # ---- supervised LR on LM features ----
    Xtr, Xdv, Xte = (_matrix(rs, _SUPERVISED_FEATURES) for rs in (tr, dv, te))
    best = None
    for C in (0.01, 0.1, 1.0, 10.0):
        pipe = Pipeline([("scaler", StandardScaler()), ("lr", LogisticRegression(C=C, max_iter=5000, class_weight="balanced", random_state=SEED))])
        pipe.fit(Xtr, ytr)
        auc = roc_auc_score(ydv, pipe.predict_proba(Xdv)[:, 1])
        if best is None or auc > best[0]:
            best = (auc, C, pipe)
    dev_auc, best_C, pipe = best
    s_dv = pipe.predict_proba(Xdv)[:, 1]
    s_te = pipe.predict_proba(Xte)[:, 1]
    t5 = threshold_at_fpr(s_dv[ydv == 0], 0.05)
    t1 = threshold_at_fpr(s_dv[ydv == 0], 0.01)
    metrics["lm_feature_lr"] = {
        "features": _SUPERVISED_FEATURES,
        "best_C": best_C,
        "dev_auc": float(dev_auc),
        "threshold_fpr5": float(t5),
        "threshold_fpr1": float(t1),
        "test": eval_binary(yte, s_te, t5, "lm_lr"),
        "test_at_fpr1": eval_binary(yte, s_te, t1, "lm_lr"),
        "coef_std": {n: float(c) for n, c in zip(_SUPERVISED_FEATURES, pipe.named_steps["lr"].coef_[0])},
    }
    for r, v in zip(rows, pipe.predict_proba(_matrix(rows, _SUPERVISED_FEATURES))[:, 1]):
        preds[r["id"]]["lm_feature_lr"] = float(v)

    # univariate diagnostic AUCs on test
    uni = {}
    for c in _SUPERVISED_FEATURES:
        v = np.array([float(r.get(c, med[c])) for r in te])
        auc = roc_auc_score(yte, v)
        uni[c] = {"test_auc_raw": float(auc), "auc_ai_higher": float(max(auc, 1 - auc)), "direction": "ai_higher" if auc >= 0.5 else "ai_lower"}
    metrics["univariate_test"] = uni

    write_jsonl(
        RESULTS / f"{NAME}_predictions.jsonl",
        [
            {"id": r["id"], "pair_id": r["pair_id"], "split": r["split"], "label": r["label"], "source": r["source"], **preds[r["id"]]}
            for r in rows
        ],
    )
    write_json(RESULTS / f"{NAME}_metrics.json", metrics)

    # persist the LM-feature LR for reuse by the evasion / cross-model / tool modules
    import joblib

    (RESULTS / "models").mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {"pipe": pipe, "features": _SUPERVISED_FEATURES, "medians": med, "threshold_fpr5": float(t5), "threshold_fpr1": float(t1)},
        RESULTS / "models" / "lm_feature_lr.joblib",
    )
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("univariate_test",)}, ensure_ascii=False, indent=2, default=float))
    return metrics


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--recompute", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    if args.recompute or not LM_FEATURES_PATH.exists():
        compute_lm_features(workers=args.workers)
    train_and_evaluate()
