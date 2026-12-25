"""Resumable downloader for the remaining local model files (hf-mirror.com).

Usage: python scripts/download_models.py
Only model weights needed for inference are fetched (no TF/Flax duplicates).
"""
from __future__ import annotations

import os
import sys
import time

import requests

MIRROR = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com").rstrip("/")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

FILES = {
    "Qwen/Qwen2.5-0.5B-Instruct": (
        "models/qwen2.5-0.5b-instruct",
        ["model.safetensors", "config.json", "generation_config.json", "merges.txt", "vocab.json", "tokenizer.json", "tokenizer_config.json"],
    ),
    "Hello-SimpleAI/chatgpt-detector-roberta-chinese": (
        "models/chatgpt-detector-roberta-chinese",
        ["pytorch_model.bin", "config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"],
    ),
}

# known sizes (bytes) to skip already-complete files; None -> HEAD check
EXPECTED: dict[str, int] = {}


def download(url: str, dest: str, expected: int | None = None, retries: int = 30) -> bool:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(retries):
        pos = os.path.getsize(dest) if os.path.exists(dest) else 0
        if expected and pos == expected:
            return True
        headers = {"Range": f"bytes={pos}-"} if pos > 0 else {}
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=(15, 60), allow_redirects=True)
            if pos > 0 and r.status_code == 200:
                # server ignored Range: restart from scratch
                pos, mode = 0, "wb"
            elif r.status_code == 206:
                mode = "ab"
            elif r.status_code == 200:
                mode = "wb"
            else:
                print("HTTP", r.status_code, url, flush=True)
                time.sleep(3)
                continue
            total = expected or (int(r.headers.get("Content-Range", "bytes 0-0/0").split("/")[-1]) if r.headers.get("Content-Range") else None)
            with open(dest, mode) as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
            pos2 = os.path.getsize(dest)
            if total and pos2 < total:
                print(f"partial {dest} {pos2}/{total}, retry", flush=True)
                continue
            return True
        except Exception as e:  # network hiccup
            print("retry", attempt, dest, type(e).__name__, str(e)[:80], flush=True)
            time.sleep(3)
    return False


def main():
    for repo, (dest, files) in FILES.items():
        for fn in files:
            local = os.path.join(ROOT, dest, fn)
            exp = EXPECTED.get(fn)
            if exp and os.path.exists(local) and os.path.getsize(local) != exp:
                # size differs (e.g. detector): accept if > 300MB, verified at load time
                if os.path.getsize(local) > 300_000_000 and fn == "pytorch_model.bin":
                    print("skip (exists, verify at load)", local, os.path.getsize(local), flush=True)
                    continue
            ok = download(f"{MIRROR}/{repo}/resolve/main/{fn}", local, expected=exp)
            print("OK" if ok else "FAIL", local, os.path.getsize(local) if os.path.exists(local) else -1, flush=True)


if __name__ == "__main__":
    main()
