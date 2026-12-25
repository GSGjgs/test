"""Experiment 2: controlled evasion ("去 AI 味" rewriting) experiments.

Variants per AI sample (all derived from the same HC3-ChatGPT test text):
  m0_orig            original AI text
  m1_prompt_deai     Qwen2.5-0.5B-Instruct rewrite with a "de-AI-flavor" prompt
  m1p_prompt_para    Qwen2.5-0.5B-Instruct neutral paraphrase control (same model, no style prompt)
  m2_light/medium/strong   rule-based humanizer (our auxiliary tool) at 3 strengths
  m3_hybrid          prompt rewrite (m1) followed by rule humanizer (medium)
  m4_adaptive        detector-guided adaptive rule attack (built in exp4_adaptive.py)

Run:
  python -m src.experiments.exp2_evasion generate --n 50 --para 30 --workers 4
  python -m src.experiments.exp2_evasion score
  python -m src.experiments.exp2_evasion summarize
"""
from __future__ import annotations

import argparse
import difflib
import json
import os
import re
import time
from collections import defaultdict

import numpy as np
import pandas as pd

from ..common import DATA_PROC, RESULTS, SEED, read_jsonl, write_json, write_jsonl

SAMPLES_PATH = RESULTS / "evasion_samples.jsonl"
VARIANTS_PATH = RESULTS / "evasion_variants.jsonl"
SCORES_PATH = RESULTS / "evasion_scores.csv"
SUMMARY_PATH = RESULTS / "evasion_summary.json"

VARIANT_KEYS = ["m0_orig", "m1_prompt_deai", "m1p_prompt_para", "m2_light", "m2_medium", "m2_strong", "m3_hybrid", "m4_adaptive"]
METHOD_LABELS = {
    "m0_orig": "M0 原始 AI 文本",
    "m1_prompt_deai": "M1 Prompt 改写（去AI味指令）",
    "m1p_prompt_para": "M1' Prompt 中性复述（对照）",
    "m2_light": "M2a 规则改写·轻",
    "m2_medium": "M2b 规则改写·中",
    "m2_strong": "M2c 规则改写·强",
    "m3_hybrid": "M3 混合（Prompt→规则）",
    "m4_adaptive": "M4 检测器引导自适应攻击",
}


# ---------------------------------------------------------------------------
# sample selection
# ---------------------------------------------------------------------------
def select_samples(n: int = 50, lo: int = 120, hi: int = 420, seed: int = SEED) -> list[dict]:
    rows = [r for r in read_jsonl(DATA_PROC / "dataset_test.jsonl") if r["label"] == 1 and lo <= r["n_chars"] <= hi]
    rng = np.random.default_rng(seed)
    by_src = defaultdict(list)
    for r in rows:
        by_src[r["source"]].append(r)
    total = len(rows)
    picked, used = [], 0
    for src, items in sorted(by_src.items()):
        quota = max(1, int(round(n * len(items) / total))) if len(items) >= 5 else min(len(items), 1)
        idx = rng.permutation(len(items))[:quota]
        for i in idx:
            picked.append(items[i])
            used += 1
    # top up / trim to exactly n
    rest = [r for r in rows if r not in picked]
    rng.shuffle(rest)
    while len(picked) < n and rest:
        picked.append(rest.pop())
    picked = picked[:n]
    out = [{"id": i, "sample_id": f"E{i:03d}", "source": r["source"], "pair_id": r["pair_id"], "text": r["text"], "n_chars": r["n_chars"]} for i, r in enumerate(picked, 1)]
    write_jsonl(SAMPLES_PATH, out)
    return out


# ---------------------------------------------------------------------------
# parallel prompt rewriting (Qwen)
# ---------------------------------------------------------------------------
_W: dict = {}


def _init_qwen_worker(threads: int = 4):
    import torch

    torch.set_num_threads(threads)
    from ..lm import load_qwen

    _W["tok"], _W["model"] = load_qwen()


def _rewrite_task(args) -> dict:
    sid, text, mode, max_new = args
    from ..lm import REWRITE_PROMPTS, _clean_generation, _render_chat

    import torch

    tok, model = _W["tok"], _W["model"]
    prompt = _render_chat(
        tok,
        [
            {"role": "system", "content": "你是一名中文写作风格编辑。"},
            {"role": "user", "content": REWRITE_PROMPTS[mode].format(text=text)},
        ],
    )
    inputs = tok(prompt, return_tensors="pt")
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            top_k=0,
            repetition_penalty=1.05,
            pad_token_id=tok.eos_token_id,
        )
    new = out[0, inputs["input_ids"].shape[1] :]
    return {"sample_id": sid, "mode": mode, "text": _clean_generation(tok.decode(new, skip_special_tokens=True))}


def generate(n: int = 50, para: int = 30, workers: int = 4, threads: int = 4, resume: bool = True) -> None:
    from concurrent.futures import ProcessPoolExecutor

    from ..humanizer import humanize

    samples = read_jsonl(SAMPLES_PATH) if SAMPLES_PATH.exists() else select_samples(n=n)
    samples = samples[:n]

    existing: dict[str, dict] = {}
    if resume and VARIANTS_PATH.exists():
        for r in read_jsonl(VARIANTS_PATH):
            existing[r["sample_id"]] = r

    todo = []
    for i, s in enumerate(samples):
        cur = existing.setdefault(s["sample_id"], {"sample_id": s["sample_id"], "source": s["source"], "m0_orig": s["text"]})
        max_new = int(min(480, max(120, len(s["text"]) * 1.9 + 30)))
        if para > 0 and i < para and not cur.get("m1p_prompt_para"):
            todo.append((s["sample_id"], s["text"], "paraphrase", max_new))
        if not cur.get("m1_prompt_deai"):
            todo.append((s["sample_id"], s["text"], "deai", max_new))

    print(f"rewrites to run: {len(todo)} (workers={workers})", flush=True)
    t0 = time.time()
    if todo:
        # longest jobs first to balance workers
        todo.sort(key=lambda a: -len(a[1]))
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_qwen_worker, initargs=(threads,)) as ex:
            for k, res in enumerate(ex.map(_rewrite_task, todo), 1):
                cur = existing[res["sample_id"]]
                key = "m1_prompt_deai" if res["mode"] == "deai" else "m1p_prompt_para"
                cur[key] = res["text"]
                if k % 5 == 0 or k == len(todo):
                    print(f"  {k}/{len(todo)} done, {time.time()-t0:.0f}s, last len={len(res['text'])}", flush=True)
                    write_jsonl(VARIANTS_PATH, [existing[s["sample_id"]] for s in samples if s["sample_id"] in existing])

    # rule-based variants + hybrid (deterministic, cheap)
    for s in samples:
        cur = existing[s["sample_id"]]
        if not cur.get("m2_light"):
            cur["m2_light"] = humanize(s["text"], "light", seed=SEED).text
            cur["m2_medium"] = humanize(s["text"], "medium", seed=SEED).text
            cur["m2_strong"] = humanize(s["text"], "strong", seed=SEED).text
            cur["n_edits_medium"] = humanize(s["text"], "medium", seed=SEED).n_edits
        if cur.get("m1_prompt_deai") and not cur.get("m3_hybrid"):
            cur["m3_hybrid"] = humanize(cur["m1_prompt_deai"], "medium", seed=SEED).text
    write_jsonl(VARIANTS_PATH, [existing[s["sample_id"]] for s in samples])
    print("saved variants ->", VARIANTS_PATH)


# ---------------------------------------------------------------------------
# scoring & semantic similarity
# ---------------------------------------------------------------------------
def _char_ngrams(t: str, n: int = 2) -> dict[str, int]:
    t = re.sub(r"\s+", "", t)
    out: dict[str, int] = defaultdict(int)
    for i in range(max(0, len(t) - n + 1)):
        out[t[i : i + n]] += 1
    return out


def cosine(a: str, b: str) -> float:
    va, vb = _char_ngrams(a), _char_ngrams(b)
    if not va or not vb:
        return 0.0
    keys = set(va) | set(vb)
    dot = sum(va.get(k, 0) * vb.get(k, 0) for k in keys)
    na = sum(v * v for v in va.values()) ** 0.5
    nb = sum(v * v for v in vb.values()) ** 0.5
    return float(dot / (na * nb + 1e-9))


def _numbers(t: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?%?", t)


def number_retention(src: str, dst: str) -> float:
    a, b = _numbers(src), _numbers(dst)
    if not a:
        return 1.0
    from collections import Counter

    ca, cb = Counter(a), Counter(b)
    kept = sum(min(c, cb.get(k, 0)) for k, c in ca.items())
    return float(kept / len(a))


def similarity(src: str, dst: str) -> dict:
    if not dst:
        return {"char2_cosine": float("nan"), "seq_ratio": float("nan"), "number_retention": float("nan"), "length_ratio": float("nan")}
    return {
        "char2_cosine": cosine(src, dst),
        "seq_ratio": float(difflib.SequenceMatcher(None, src, dst).ratio()),
        "number_retention": number_retention(src, dst),
        "length_ratio": len(dst) / max(len(src), 1),
    }


def score_all_variants(workers: int = 7) -> pd.DataFrame:
    from ..detectors.score_all import score_texts

    variants = read_jsonl(VARIANTS_PATH)
    # also include adaptive variants if produced
    adapt_path = RESULTS / "adaptive_variants.jsonl"
    if adapt_path.exists():
        adapt = {r["sample_id"]: r.get("m4_adaptive", "") for r in read_jsonl(adapt_path)}
        for v in variants:
            v["m4_adaptive"] = adapt.get(v["sample_id"], v.get("m4_adaptive", ""))
    frames = []
    for key in VARIANT_KEYS:
        idx = [i for i, v in enumerate(variants) if v.get(key)]
        if not idx:
            continue
        texts = [variants[i][key] for i in idx]
        df = score_texts(texts, workers=workers, use_neural=True, use_lm=True)
        df["method"] = key
        df["sample_id"] = [variants[i]["sample_id"] for i in idx]
        df["source"] = [variants[i]["source"] for i in idx]
        df["orig_text"] = [variants[i]["m0_orig"] for i in idx]
        sims = [similarity(variants[i]["m0_orig"], variants[i][key]) for i in idx]
        for k in ("char2_cosine", "seq_ratio", "number_retention", "length_ratio"):
            df[k] = [s[k] for s in sims]
        df["n_chars"] = df["text"].str.len()
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)
    all_df.to_csv(SCORES_PATH, index=False, encoding="utf-8-sig")
    print("saved", SCORES_PATH, all_df.shape)
    return all_df


def summarize() -> dict:
    from ..detectors.score_all import thresholds

    thr = thresholds()
    df = pd.read_csv(SCORES_PATH)
    # human reference (test split humans) for AUC of attacked sets
    hum = pd.read_csv(RESULTS / "test_all_scores.csv")
    human = hum[hum["label"] == 0]

    detectors = {
        "stylometric_lr": ("score_stylo_lr", thr["stylo_lr"]),
        "lm_feature_lr": ("score_lm_lr", thr["lm_lr"]),
        "perplexity_zeroshot": ("score_zeroshot", thr["zeroshot"]),
        "gltr_top10": ("score_gltr", thr["gltr_top10"]),
        "neural_roberta": ("score_neural", thr["neural"]),
    }
    from sklearn.metrics import roc_auc_score

    summary: dict = {"thresholds": thr, "methods": {}, "n_samples": int(df[df.method == "m0_orig"].shape[0])}
    for method in VARIANT_KEYS:
        sub = df[df.method == method]
        if sub.empty:
            continue
        m = {"n": int(len(sub)), "mean_chars": float(sub["n_chars"].mean())}
        if method != "m0_orig":
            for k in ("char2_cosine", "seq_ratio", "number_retention", "length_ratio"):
                m[f"sim_{k}"] = float(sub[k].mean())
        for dname, (col, t) in detectors.items():
            flagged = (sub[col].values > t).astype(float)
            entry = {
                "mean_score": float(sub[col].mean()),
                "evasion_rate": float(1 - flagged.mean()),
                "detection_rate_at_thr": float(flagged.mean()),
            }
            if dname in ("stylometric_lr", "lm_feature_lr", "neural_roberta"):
                entry["auc_vs_human_test"] = float(roc_auc_score(np.r_[np.zeros(len(human)), np.ones(len(sub))], np.r_[human[col].values, sub[col].values]))
            m[dname] = entry
        # simple probability-average ensemble of the three supervised detectors
        p_cols = ["score_stylo_lr", "score_lm_lr", "score_neural"]
        ens = sub[p_cols].mean(axis=1).values
        ens_thr = float((human[p_cols].mean(axis=1)).quantile(0.95))
        m["ensemble3"] = {
            "mean_score": float(ens.mean()),
            "evasion_rate": float((ens <= ens_thr).mean()),
            "threshold_empirical_human_q95": ens_thr,
        }
        summary["methods"][method] = m
    summary["ensemble_threshold"] = float(human[["score_stylo_lr", "score_lm_lr", "score_neural"]].mean(axis=1).quantile(0.95))
    write_json(SUMMARY_PATH, summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--n", type=int, default=50)
    g.add_argument("--para", type=int, default=30)
    g.add_argument("--workers", type=int, default=4)
    g.add_argument("--threads", type=int, default=4)
    g.add_argument("--resume", action="store_true", default=True)
    s = sub.add_parser("score")
    s.add_argument("--workers", type=int, default=7)
    sub.add_parser("summarize")
    args = ap.parse_args()
    if args.cmd == "generate":
        generate(n=args.n, para=args.para, workers=args.workers, threads=args.threads, resume=args.resume)
    elif args.cmd == "score":
        score_all_variants(workers=args.workers)
    elif args.cmd == "summarize":
        summarize()
