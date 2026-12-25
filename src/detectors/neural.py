"""Detector 4: off-the-shelf supervised neural detector (Hello-SimpleAI/chatgpt-detector-roberta-chinese).

This model was fine-tuned by the HC3 authors on (a subset of) HC3-Chinese. We evaluate it
on our question-level held-out split (in-domain) and later on modern LLM outputs (out-of-domain),
which exposes its main weakness: source-model / domain dependence.
"""
from __future__ import annotations

import json
import time

import numpy as np

from ..common import DATA_PROC, RESULTS, read_jsonl, write_json, write_jsonl
from ..metrics import eval_binary, threshold_at_fpr

NAME = "neural"
MODEL_PATH = "models/chatgpt-detector-roberta-chinese"
_cache: dict = {}


def load_detector():
    if "tok" in _cache:
        return _cache["tok"], _cache["model"], _cache["ai_idx"]
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    import os

    torch.set_num_threads(min(16, os.cpu_count() or 8))
    tok = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
    model.eval()
    id2label = {int(k): str(v) for k, v in model.config.id2label.items()}
    ai_idx = None
    for i, lab in id2label.items():
        low = lab.lower()
        if any(k in low for k in ("chatgpt", "fake", "ai", "machine", "generated")) or lab in ("LABEL_1", "1"):
            ai_idx = i
    if ai_idx is None:
        ai_idx = 1
    _cache.update(tok=tok, model=model, ai_idx=ai_idx, id2label=id2label)
    return tok, model, ai_idx


def score_texts(texts: list[str], batch_size: int = 32, max_length: int = 512) -> tuple[np.ndarray, list[str]]:
    """Return P(AI) for each text (truncated to max_length tokens) and label names.

    Length-sorted batching reduces padding and speeds up CPU inference ~2x.
    """
    import torch

    tok, model, ai_idx = load_detector()
    order = np.argsort([len(t) for t in texts])
    probs = np.zeros(len(texts), dtype=float)
    with torch.no_grad():
        for i in range(0, len(order), batch_size):
            idx = order[i : i + batch_size]
            batch = [texts[j] if texts[j].strip() else "。 " for j in idx]
            enc = tok(batch, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
            logits = model(**enc).logits
            probs[idx] = torch.softmax(logits.float(), dim=-1)[:, ai_idx].numpy()
    return probs, [model.config.id2label[i] for i in sorted(model.config.id2label)]


def predict_split(split: str) -> list[dict]:
    rows = read_jsonl(DATA_PROC / f"dataset_{split}.jsonl")
    scores, labels = score_texts([r["text"] for r in rows])
    return [
        {"id": r["id"], "pair_id": r["pair_id"], "split": split, "label": r["label"], "source": r["source"], "score_neural": float(s)}
        for r, s in zip(rows, scores)
    ]


def train_and_evaluate() -> dict:
    t0 = time.time()
    tok, model, ai_idx = load_detector()
    print("id2label:", model.config.id2label, "ai_idx:", ai_idx)
    dev = predict_split("dev")
    test = predict_split("test")
    train = predict_split("train")
    ydev = np.array([r["label"] for r in dev])
    yte = np.array([r["label"] for r in test])
    sdev = np.array([r["score_neural"] for r in dev])
    ste = np.array([r["score_neural"] for r in test])
    t5 = threshold_at_fpr(sdev[ydev == 0], 0.05)
    t1 = threshold_at_fpr(sdev[ydev == 0], 0.01)
    metrics = {
        "model": "Hello-SimpleAI/chatgpt-detector-roberta-chinese",
        "id2label": {str(k): v for k, v in model.config.id2label.items()},
        "ai_index": ai_idx,
        "threshold_fpr5": float(t5),
        "threshold_fpr1": float(t1),
        "test_at_fpr5": eval_binary(yte, ste, t5, "neural"),
        "test_at_fpr1": eval_binary(yte, ste, t1, "neural"),
        "test_at_0.5": eval_binary(yte, ste, 0.5, "neural"),
        "n_train": len(train),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    # domain breakdown at calibrated threshold
    from collections import defaultdict

    by = defaultdict(list)
    for r in test:
        by[r["source"]].append((r["label"], r["score_neural"]))
    metrics["domain_test"] = {
        src: {
            "n_human": sum(1 for y, _ in v if y == 0),
            "n_ai": sum(1 for y, _ in v if y == 1),
            "fpr": float(np.mean([s > t5 for y, s in v if y == 0])) if any(y == 0 for y, _ in v) else None,
            "tpr": float(np.mean([s > t5 for y, s in v if y == 1])) if any(y == 1 for y, _ in v) else None,
        }
        for src, v in by.items()
    }
    write_jsonl(RESULTS / f"{NAME}_predictions.jsonl", train + dev + test)
    write_json(RESULTS / f"{NAME}_metrics.json", metrics)
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    return metrics


if __name__ == "__main__":
    train_and_evaluate()
