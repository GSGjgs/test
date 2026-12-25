"""Experiment 4 (extension): detector-guided adaptive attack (M4).

Threat model: the adversary can query the three supervised detectors (style LR, LM-feature LR,
neural RoBERTa) as a black box, and searches over rule-humanizer variants (seeds x strengths,
two rounds) for the candidate with the lowest mean AI probability. This upper-bounds how far a
motivated evader can push a text without an LLM, and shows that static thresholds are fragile
under adaptive pressure.

Run: python -m src.experiments.exp4_adaptive --rounds 2 --workers 7
"""
from __future__ import annotations

import argparse
from collections import defaultdict

import joblib
import numpy as np
import pandas as pd

from ..common import RESULTS, read_jsonl, write_jsonl
from ..detectors.score_all import lm_features_parallel
from ..features import feature_vector
from ..humanizer import humanize
from .exp2_evasion import similarity

OUT_PATH = RESULTS / "adaptive_variants.jsonl"


def _candidates(text: str, round_idx: int) -> list[tuple[str, str]]:
    out = []
    if round_idx == 0:
        for strength in ("light", "medium", "strong"):
            for seed in (1, 2, 3, 4):
                out.append((f"{strength}-s{seed}", humanize(text, strength, seed=seed).text))
    else:
        for strength in ("light", "medium"):
            for seed in (101, 102, 103, 104, 105):
                out.append((f"{strength}-s{seed}", humanize(text, strength, seed=seed).text))
    return out


def main(rounds: int = 2, workers: int = 7) -> None:
    from ..detectors.neural import score_texts as neural_scores

    variants = read_jsonl(RESULTS / "evasion_variants.jsonl")
    stylo = joblib.load(RESULTS / "models" / "stylometric.joblib")
    lm_lr = joblib.load(RESULTS / "models" / "lm_feature_lr.joblib")
    cols = lm_lr["features"]

    def score_batch(texts: list[str]) -> np.ndarray:
        X = np.asarray([feature_vector(t) for t in texts], dtype=float)
        p1 = stylo["lr"].predict_proba(X)[:, 1]
        feats = lm_features_parallel(texts, workers=workers)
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
        p2 = lm_lr["pipe"].predict_proba(fdf[cols].values)[:, 1]
        p3, _ = neural_scores(texts)
        return (p1 + p2 + p3) / 3.0

    current = [v["m0_orig"] for v in variants]
    best_score = np.ones(len(variants)) * 1.0
    best_text = list(current)
    best_cfg = ["orig"] * len(variants)
    traces: list[list[str]] = [[] for _ in variants]

    for r in range(rounds):
        cand_lists = [_candidates(current[i], r) for i in range(len(variants))]
        flat = [(i, cfg, txt) for i, cl in enumerate(cand_lists) for cfg, txt in cl]
        scores = score_batch([t for _, _, t in flat])
        by_i = defaultdict(list)
        for (i, cfg, txt), s in zip(flat, scores):
            by_i[i].append((float(s), cfg, txt))
        for i, items in by_i.items():
            s, cfg, txt = min(items, key=lambda x: x[0])
            traces[i].append(f"r{r+1}:{cfg}={s:.3f}")
            if s < best_score[i]:
                best_score[i], best_text[i], best_cfg[i] = s, txt, cfg
        current = list(best_text)
        print(f"round {r+1} done: {len(flat)} candidates scored; mean best={best_score.mean():.3f}", flush=True)

    results = []
    for i, v in enumerate(variants):
        sim = similarity(v["m0_orig"], best_text[i])
        results.append(
            {
                "sample_id": v["sample_id"],
                "m4_adaptive": best_text[i],
                "best_ensemble_score": float(best_score[i]),
                "best_cfg": best_cfg[i],
                "trace": " | ".join(traces[i]),
                **sim,
            }
        )
    write_jsonl(OUT_PATH, results)
    print("saved", OUT_PATH, "mean best score", float(best_score.mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--workers", type=int, default=7)
    args = ap.parse_args()
    main(rounds=args.rounds, workers=args.workers)
