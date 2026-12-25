"""Experiment 1: benchmark all detectors on the HC3-Chinese held-out test split.

Aggregates the per-detector prediction files into a single test score table,
computes the comparison table (AUC, TPR@FPR=5%/1%, F1 at calibrated threshold),
domain / length-bucket error analysis, false-positive cases, and the ROC figure.

Run: python -m src.experiments.exp1_detection
"""
from __future__ import annotations

import json
from collections import defaultdict

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

from ..common import DATA_PROC, FIGURES, RESULTS, read_json, read_jsonl, write_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

DETECTORS = [
    ("score_stylo_lr", "D1 风格特征 LR", "stylometric_lr"),
    ("score_zeroshot", "D2 困惑度零样本 (−NLL)", "perplexity_zeroshot"),
    ("score_gltr", "D2' GLTR Top-10 比例", "gltr_top10"),
    ("score_lm_lr", "D3 LM 特征 LR", "lm_feature_lr"),
    ("score_neural", "D4 有监督 RoBERTa", "neural_roberta"),
    ("score_stylo_gbdt", "D1' 风格特征 GBDT", "stylometric_gbdt"),
]


def build_test_scores() -> pd.DataFrame:
    test_rows = read_jsonl(DATA_PROC / "dataset_test.jsonl")
    df = pd.DataFrame({"id": [r["id"] for r in test_rows], "pair_id": [r["pair_id"] for r in test_rows], "source": [r["source"] for r in test_rows], "label": [r["label"] for r in test_rows], "n_chars": [r["n_chars"] for r in test_rows]})
    df["text"] = [r["text"] for r in test_rows]

    st = {r["id"]: r for r in read_jsonl(RESULTS / "stylometric_predictions.jsonl")}
    pp = {r["id"]: r for r in read_jsonl(RESULTS / "perplexity_predictions.jsonl")}
    nn = {r["id"]: r for r in read_jsonl(RESULTS / "neural_predictions.jsonl")}
    df["score_stylo_lr"] = [st[i]["score_lr"] for i in df["id"]]
    df["score_stylo_gbdt"] = [st[i]["score_gbdt"] for i in df["id"]]
    df["score_zeroshot"] = [pp[i]["zeroshot_neg_nll"] for i in df["id"]]
    df["score_gltr"] = [pp[i]["gltr_top10"] for i in df["id"]]
    df["score_lm_lr"] = [pp[i]["lm_feature_lr"] for i in df["id"]]
    df["score_neural"] = [nn[i]["score_neural"] for i in df["id"]]
    df.to_csv(RESULTS / "test_all_scores.csv", index=False, encoding="utf-8-sig")
    return df


def summarize(df: pd.DataFrame) -> dict:
    from ..metrics import eval_binary
    from ..detectors.score_all import thresholds

    thr = thresholds()
    thr["stylo_gbdt"] = read_json(RESULTS / "stylometric_metrics.json")["thresholds"]["gbdt_fpr5"]
    out = {"detectors": {}, "n": {"human": int((df.label == 0).sum()), "ai": int((df.label == 1).sum())}}
    for col, label, key in DETECTORS:
        t = thr[key]
        m = eval_binary(df["label"].values, df[col].values, t, key)
        out["detectors"][key] = {"label": label, "column": col, **m}

    # length-bucket analysis on humans (false positives) and AI (misses)
    df = df.copy()
    df["len_bucket"] = pd.cut(df["n_chars"], bins=[0, 150, 250, 2000], labels=["短(<150字)", "中(150-250)", "长(>250字)"])
    out["by_length_bucket"] = {}
    for col, label, key in DETECTORS:
        t = thr[key]
        rows = {}
        for b in ["短(<150字)", "中(150-250)", "长(>250字)"]:
            sub = df[df.len_bucket == b]
            rows[str(b)] = {
                "n_human": int((sub.label == 0).sum()),
                "n_ai": int((sub.label == 1).sum()),
                "fpr": float((sub[sub.label == 0][col] > t).mean()) if (sub.label == 0).any() else None,
                "tpr": float((sub[sub.label == 1][col] > t).mean()) if (sub.label == 1).any() else None,
            }
        out["by_length_bucket"][key] = rows

    # domain analysis
    out["by_domain"] = {}
    for col, label, key in DETECTORS[:5]:
        t = thr[key]
        rows = {}
        for src, sub in df.groupby("source"):
            rows[src] = {
                "n_human": int((sub.label == 0).sum()),
                "n_ai": int((sub.label == 1).sum()),
                "fpr": float((sub[sub.label == 0][col] > t).mean()),
                "tpr": float((sub[sub.label == 1][col] > t).mean()),
            }
        out["by_domain"][key] = rows

    # false positives: human texts flagged by >= 2 supervised detectors
    cols = ["score_stylo_lr", "score_lm_lr", "score_neural", "score_zeroshot"]
    keys = ["stylo_lr", "lm_lr", "neural", "zeroshot"]
    hum = df[df.label == 0].copy()
    hum["n_flagged"] = sum((hum[c] > thr[k]).astype(int) for c, k in zip(cols, keys))
    fp = hum[hum.n_flagged >= 2].sort_values(["n_flagged", "score_neural"], ascending=False).head(10)
    out["false_positive_examples"] = [
        {"id": r.id, "source": r.source, "n_chars": int(r.n_chars), "n_flagged": int(r.n_flagged), "text": r.text[:300],
         "scores": {k: round(float(getattr(r, c)), 3) for c, k in zip(cols, keys)}}
        for r in fp.itertuples()
    ]
    write_json(RESULTS / "exp1_summary.json", out)
    return out


def plot_roc(df: pd.DataFrame) -> None:
    FIGURES.mkdir(exist_ok=True)
    plt.figure(figsize=(6.2, 5.4), dpi=160)
    colors = ["#1f77b4", "#ff7f0e", "#8c564b", "#2ca02c", "#d62728", "#9467bd"]
    for (col, label, key), c in zip(DETECTORS, colors):
        fpr, tpr, _ = roc_curve(df["label"], df[col])
        auc = np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr)
        plt.plot(fpr, tpr, color=c, lw=1.8, label=f"{label} (AUC={auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.5)
    plt.axvline(0.05, color="gray", ls=":", lw=1)
    plt.text(0.052, 0.02, "FPR=5%", color="gray", fontsize=8)
    plt.xlabel("假阳性率 FPR (人类文本被误判)")
    plt.ylabel("真阳性率 TPR (AI 文本被检出)")
    plt.title("图1 六种检测器在 HC3-中文 测试集上的 ROC 曲线 (n=600)")
    plt.legend(loc="lower right", fontsize=8)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig1_roc.png")
    plt.close()


if __name__ == "__main__":
    df = build_test_scores()
    s = summarize(df)
    plot_roc(df)
    for k, v in s["detectors"].items():
        print(f"{k:22s} AUC={v[f'auc_{k}']:.3f} TPR@5%={v[f'tpr_at_fpr5_{k}']:.3f} TPR@1%={v[f'tpr_at_fpr1_{k}']:.3f} F1={v['f1']:.3f} FPR={v['fpr']:.3f}")
