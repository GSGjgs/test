"""Data preparation: HC3-Chinese -> clean paired dataset with question-level splits.

Source: Hello-SimpleAI/HC3-Chinese (CC-BY-SA-4.0), human answers vs. ChatGPT answers.
Run: python -m src.data
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

import numpy as np

from .common import DATA_PROC, DATA_RAW, SEED, read_jsonl, write_json, write_jsonl

SOURCES = ["baike", "open_qa", "nlpcc_dbqa", "psychology", "medicine", "finance", "law"]
MIN_CHARS = 120
MAX_CHARS = 2000
# Target number of QA pairs per split (each pair yields 1 human + 1 AI text).
SPLIT_SIZE = {"train": 800, "dev": 200, "test": 300}


def _first_valid(x) -> str | None:
    if not isinstance(x, list):
        return None
    for item in x:
        if isinstance(item, str):
            t = item.strip()
            if t:
                return t
    return None


def clean_text(t: str) -> str:
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"[ \t\u3000]+", " ", t)
    t = re.sub(r"\n{3,}", "\n\n", t)
    t = re.sub(r" ?\n ?", "\n", t)
    return t.strip()


def _norm_key(t: str) -> str:
    return re.sub(r"\s+", "", t)[:120]


def build_pairs() -> list[dict]:
    raw = read_jsonl(DATA_RAW / "hc3_zh_all.jsonl")
    pairs, seen = [], set()
    for r in raw:
        h, a = _first_valid(r.get("human_answers")), _first_valid(r.get("chatgpt_answers"))
        if not h or not a:
            continue
        h, a = clean_text(h), clean_text(a)
        if not (MIN_CHARS <= len(h) <= MAX_CHARS and MIN_CHARS <= len(a) <= MAX_CHARS):
            continue
        if _norm_key(h) == _norm_key(a):
            continue
        key = (_norm_key(h), _norm_key(a))
        if key in seen:
            continue
        seen.add(key)
        pairs.append(
            {
                "source": r.get("source", "unknown"),
                "question": (r.get("question") or "").strip(),
                "human": h,
                "ai": a,
            }
        )
    return pairs


def assign_splits(pairs: list[dict], seed: int = SEED) -> list[dict]:
    """Stratified-by-source, group-level (question-level) split with fixed sizes."""
    rng = np.random.default_rng(seed)
    by_src: dict[str, list[int]] = defaultdict(list)
    for i, p in enumerate(pairs):
        by_src[p["source"]].append(i)

    # Quota per (source, split) proportional to source share, then fix rounding.
    total_target = sum(SPLIT_SIZE.values())
    quotas: dict[str, dict[str, int]] = {}
    for src, idxs in by_src.items():
        share = len(idxs) / len(pairs)
        q = {sp: int(round(n * share)) for sp, n in SPLIT_SIZE.items()}
        # clamp to available
        while sum(q.values()) > len(idxs):
            sp = max(q, key=q.get)
            q[sp] -= 1
        while sum(q.values()) < min(len(idxs), int(round(total_target * share))):
            sp = min(q, key=q.get)
            if sum(q.values()) < len(idxs):
                q[sp] += 1
            else:
                break
        quotas[src] = q

    rows = []
    for src, idxs in by_src.items():
        perm = rng.permutation(len(idxs))
        order = [idxs[j] for j in perm]
        pos = 0
        for sp in ("train", "dev", "test"):
            n = min(quotas[src][sp], max(0, len(order) - pos))
            for i in order[pos : pos + n]:
                rows.append({**pairs[i], "split": sp, "source": src})
            pos += n
        for i in order[pos:]:
            rows.append({**pairs[i], "split": "unused", "source": src})
    rows.sort(key=lambda r: (r["split"], r["source"], r["human"][:30]))
    return rows


def main() -> None:
    pairs = build_pairs()
    print("usable pairs:", len(pairs), Counter(p["source"] for p in pairs))
    rows = assign_splits(pairs)
    rows = [r for r in rows if r["split"] != "unused"]

    pair_rows, text_rows = [], []
    pid = 0
    for r in rows:
        pid += 1
        p = f"P{pid:05d}"
        pair_rows.append(
            {
                "pair_id": p,
                "source": r["source"],
                "split": r["split"],
                "question": r["question"],
                "human": r["human"],
                "ai": r["ai"],
                "human_len": len(r["human"]),
                "ai_len": len(r["ai"]),
            }
        )
        for label, text in ((0, r["human"]), (1, r["ai"])):
            text_rows.append(
                {
                    "id": f"{p}_{'human' if label == 0 else 'ai'}",
                    "pair_id": p,
                    "source": r["source"],
                    "split": r["split"],
                    "label": label,
                    "text": text,
                    "n_chars": len(text),
                }
            )

    for sp in ("train", "dev", "test"):
        write_jsonl(DATA_PROC / f"dataset_{sp}.jsonl", [t for t in text_rows if t["split"] == sp])
        write_jsonl(DATA_PROC / f"pairs_{sp}.jsonl", [p for p in pair_rows if p["split"] == sp])
    write_jsonl(DATA_PROC / "all_texts.jsonl", text_rows)

    stats = {
        "n_pairs": len(pair_rows),
        "n_texts": len(text_rows),
        "by_split_source": Counter((p["split"], p["source"]) for p in pair_rows).most_common(),
        "human_len_mean": float(np.mean([len(p["human"]) for p in pair_rows])),
        "ai_len_mean": float(np.mean([len(p["ai"]) for p in pair_rows])),
        "min_chars": MIN_CHARS,
        "max_chars": MAX_CHARS,
        "seed": SEED,
    }
    write_json(DATA_PROC / "data_stats.json", stats)
    print({k: v for k, v in stats.items() if k != "by_split_source"})
    print(Counter((p["split"], p["source"]) for p in pair_rows))


if __name__ == "__main__":
    main()
