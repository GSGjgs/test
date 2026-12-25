"""Download the raw HC3-Chinese corpus (CC-BY-SA-4.0) from hf-mirror.com.

Usage: python scripts/download_data.py
Output: data/raw/hc3_zh_all.jsonl  (21,726,779 bytes, one QA pair per line)

Source: https://huggingface.co/datasets/Hello-SimpleAI/HC3-Chinese  (file: all.jsonl)
The mirror is used by default because huggingface.co may be unreachable; override with HF_ENDPOINT.
"""
from __future__ import annotations

import os
import sys

import requests

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
URL = f"{MIRROR}/datasets/Hello-SimpleAI/HC3-Chinese/resolve/main/all.jsonl"
DEST = os.path.join(ROOT, "data", "raw", "hc3_zh_all.jsonl")


def main() -> int:
    os.makedirs(os.path.dirname(DEST), exist_ok=True)
    for attempt in range(5):
        try:
            with requests.get(URL, stream=True, timeout=(15, 120), allow_redirects=True) as r:
                r.raise_for_status()
                total = int(r.headers.get("content-length") or 0)
                tmp = DEST + ".part"
                with open(tmp, "wb") as f:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        if chunk:
                            f.write(chunk)
            size = os.path.getsize(tmp)
            if total and size != total:
                raise IOError(f"size mismatch: got {size}, expected {total}")
            os.replace(tmp, DEST)
            print(f"OK {DEST} ({size} bytes)")
            return 0
        except Exception as e:  # network hiccup -> retry
            print(f"attempt {attempt + 1} failed: {e}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
