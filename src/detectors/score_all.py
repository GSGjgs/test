"""Unified wrapper that scores arbitrary Chinese texts with every detector.

Used by the evasion, cross-model, watermark and adjudication experiments.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ProcessPoolExecutor

import joblib
import numpy as np
import pandas as pd

from ..common import RESULTS, read_json
from ..features import feature_vector

_STATE: dict = {}


def thresholds() -> dict:
    st = read_json(RESULTS / "stylometric_metrics.json")["thresholds"]
    pp = read_json(RESULTS / "perplexity_metrics.json")
    base = {
        "stylo_lr": st["lr_fpr5"],
        "stylo_gbdt": st["gbdt_fpr5"],
        "zeroshot": pp["zeroshot_neg_nll"]["test"]["threshold"],
        "gltr_top10": pp["gltr_top10"]["test"]["threshold"],
        "lm_lr": pp["lm_feature_lr"]["threshold_fpr5"],
        "neural": read_json(RESULTS / "neural_metrics.json")["threshold_fpr5"],
    }
    # long-form aliases used in tables / figures
    base.update(
        {
            "stylometric_lr": base["stylo_lr"],
            "stylometric_gbdt": base["stylo_gbdt"],
            "perplexity_zeroshot": base["zeroshot"],
            "lm_feature_lr": base["lm_lr"],
            "neural_roberta": base["neural"],
        }
    )
    return base


def _init_worker():
    import torch

    torch.set_num_threads(2)
    from ..lm import load_gpt2_zh

    tok, model = load_gpt2_zh()
    _STATE["tok"], _STATE["model"] = tok, model


def _score_chunk(texts: list[str]) -> list[dict]:
    from ..lm import lm_token_features

    return [lm_token_features(t, _STATE["tok"], _STATE["model"]) for t in texts]


def lm_features_parallel(texts: list[str], workers: int = 6) -> list[dict]:
    if workers <= 1 or len(texts) < 8:
        _init_worker()
        from ..lm import lm_token_features

        return [lm_token_features(t, _STATE["tok"], _STATE["model"]) for t in texts]
    chunks = [texts[i::workers] for i in range(workers)]
    chunks = [c for c in chunks if c]
    out: list[dict | None] = [None] * len(texts)
    with ProcessPoolExecutor(max_workers=len(chunks), initializer=_init_worker) as ex:
        futs = [ex.submit(_score_chunk, c) for c in chunks]
        for wi, fut in enumerate(futs):
            res = fut.result()
            idxs = list(range(wi, len(texts), workers))[: len(res)]
            for i, r in zip(idxs, res):
                out[i] = r
    return [o for o in out if o is not None]


def score_texts(texts: list[str], workers: int = 6, use_neural: bool = True, use_lm: bool = True, use_gbdt: bool = False) -> pd.DataFrame:
    """Returns a DataFrame with one row per text and one column per detector score."""
    t0 = time.time()
    texts = [t if isinstance(t, str) and t.strip() else "。" for t in texts]
    df = pd.DataFrame({"text": texts})

    stylo = joblib.load(RESULTS / "models" / "stylometric.joblib")
    X = np.asarray([feature_vector(t) for t in texts], dtype=float)
    df["score_stylo_lr"] = stylo["lr"].predict_proba(X)[:, 1]
    if use_gbdt:
        df["score_stylo_gbdt"] = stylo["gbdt"].predict_proba(np.nan_to_num(X))[:, 1]

    if use_lm:
        feats = lm_features_parallel(texts, workers=workers)
        lm_lr = joblib.load(RESULTS / "models" / "lm_feature_lr.joblib")
        cols = lm_lr["features"]
        rows = []
        for f in feats:
            d = dict(f)
            d["log_n_tokens"] = float(np.log1p(d.get("n_tokens", 0)))
            rows.append(d)
        fdf = pd.DataFrame(rows)
        for c in cols:
            if c not in fdf:
                fdf[c] = np.nan
            fdf[c] = fdf[c].fillna(lm_lr["medians"][c]).astype(float)
        df = pd.concat([df, fdf[["mean_nll", "frac_top10", "mean_log_rank", "mean_entropy", "token_nll_cv", "chunk_burstiness"]].reset_index(drop=True)], axis=1)
        df["score_zeroshot"] = -df["mean_nll"]
        df["score_gltr"] = df["frac_top10"]
        df["score_lm_lr"] = lm_lr["pipe"].predict_proba(fdf[cols].values)[:, 1]

    if use_neural:
        from .neural import score_texts as neural_scores

        df["score_neural"], _ = neural_scores(texts)

    print(f"scored {len(texts)} texts in {time.time()-t0:.1f}s", flush=True)
    return df
