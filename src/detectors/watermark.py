"""Token-level green-list watermark (Kirchenbauer et al., 2023) — compact re-implementation.

Generation: at every step the vocabulary is pseudo-randomly split into a green list
(fraction gamma) and a red list, seeded by the previous token(s) and a secret key; logits
of green tokens are shifted by +delta before sampling.

Detection: z = (|s|_green - gamma * T) / sqrt(T * gamma * (1 - gamma)); under H0 (no watermark)
z ~ N(0, 1) approximately. A text is flagged watermarked if z > z_threshold (e.g. 4.0).

We use a cheap splitmix64-style hash of (previous token, secret seed, vocab id) instead of a
keyed cryptographic PRNG — adequate for a research replica, not for production security.
"""
from __future__ import annotations

import argparse

import numpy as np

_MASK64 = (1 << 64) - 1


def _hash_vocab(prev_tokens: list[int], vocab_size: int, seed: int) -> np.ndarray:
    """Vectorised splitmix64 over vocab ids; returns uint64 hash per vocab id."""
    h = np.uint64(seed & _MASK64)
    for t in prev_tokens:
        h = np.uint64((int(h) * 1000003 + int(t) * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & _MASK64)
    v = np.arange(vocab_size, dtype=np.uint64)
    x = v * np.uint64(0x9E3779B97F4A7C15) + h
    x ^= x >> np.uint64(30)
    x *= np.uint64(0xBF58476D1CE4E5B9)
    x ^= x >> np.uint64(27)
    x *= np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return x


def green_mask(prev_tokens: list[int], vocab_size: int, gamma: float, seed: int) -> np.ndarray:
    thr = np.uint64(int(gamma * (1 << 64)) & _MASK64)
    return _hash_vocab(prev_tokens, vocab_size, seed) < thr


def _sample(logits: np.ndarray, temperature: float, top_p: float, rng: np.random.Generator) -> int:
    z = logits / max(temperature, 1e-6)
    z = z - z.max()
    p = np.exp(z)
    p = p / p.sum()
    if 0 < top_p < 1.0:
        order = np.argsort(-p)
        csum = np.cumsum(p[order])
        keep = order[: int(np.searchsorted(csum, top_p) + 1)]
        q = np.zeros_like(p)
        q[keep] = p[keep]
        p = q / q.sum()
    return int(rng.choice(len(p), p=p))


def _rep_penalty(logits: np.ndarray, seen: set[int], penalty: float) -> np.ndarray:
    if penalty == 1.0 or not seen:
        return logits
    out = logits.copy()
    idx = np.fromiter(seen, dtype=int)
    out[idx] = np.where(out[idx] > 0, out[idx] / penalty, out[idx] * penalty)
    return out


def generate_watermarked(
    tok,
    model,
    messages: list[dict],
    max_new_tokens: int = 160,
    watermark: bool = True,
    gamma: float = 0.25,
    delta: float = 2.0,
    seed: int = 20240601,
    temperature: float = 0.8,
    top_p: float = 0.9,
    repetition_penalty: float = 1.05,
    prev_window: int = 1,
) -> str:
    """Generate a chat response token-by-token with a KV cache (falls back to the uncached path
    automatically on transformers versions where the cache keyword differs)."""
    import torch

    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    V = int(model.config.vocab_size)
    eos = set(tok.all_special_ids)
    rng = np.random.default_rng(seed)
    generated: list[int] = []
    seen = set(ids)
    cache = None
    cache_kw = "cache"  # transformers >= 4.50 / 5.x; falls back to "past_key_values"
    with torch.no_grad():
        for _ in range(max_new_tokens):
            if cache is not None:
                inp = torch.tensor([[generated[-1]]])
            else:
                inp = torch.tensor([ids + generated])
            if cache is None:
                out = model(input_ids=inp, use_cache=True)
            else:
                try:
                    out = model(input_ids=inp, use_cache=True, **{cache_kw: cache})
                except TypeError:
                    cache_kw = "past_key_values" if cache_kw == "cache" else "cache"
                    out = model(input_ids=inp, use_cache=True, **{cache_kw: cache})
            cache = getattr(out, "cache", None)
            if cache is None:
                cache = getattr(out, "past_key_values", None)
            logits = out.logits[0, -1].float().numpy().astype(np.float64)
            if logits.shape[0] != V:  # some models pad the output head
                V = logits.shape[0]
            if watermark:
                prev = (ids + generated)[-prev_window:]
                mask = green_mask(prev, V, gamma, seed)
                logits = logits + delta * mask
            logits = _rep_penalty(logits, seen, repetition_penalty)
            nxt = _sample(logits, temperature, top_p, rng)
            if nxt in eos:
                break
            generated.append(nxt)
            seen.add(nxt)
    return tok.decode(generated, skip_special_tokens=True).strip()


def _is_green(prev_tokens: list[int], vid: int, seed: int, gamma: float) -> bool:
    """Scalar equivalent of green_mask(prev, V, gamma, seed)[vid] (avoids hashing the whole vocab)."""
    h = int(seed) & _MASK64
    for t in prev_tokens:
        h = (h * 1000003 + int(t) * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & _MASK64
    x = (int(vid) * 0x9E3779B97F4A7C15 + h) & _MASK64
    x ^= x >> 30
    x = (x * 0xBF58476D1CE4E5B9) & _MASK64
    x ^= x >> 27
    x = (x * 0x94D049BB133111EB) & _MASK64
    x ^= x >> 31
    thr = int(gamma * (1 << 64)) & _MASK64
    return x < thr


def detect_z(text: str, tok, gamma: float = 0.25, seed: int = 20240601, prev_window: int = 1) -> dict:
    """Compute watermark z-score over tokens of `text` (first token unusable as context)."""
    ids = tok(text, add_special_tokens=False)["input_ids"]
    greens = 0
    T = 0
    for i in range(1, len(ids)):
        greens += int(_is_green(ids[max(0, i - prev_window) : i], ids[i], seed, gamma))
        T += 1
    if T == 0:
        return {"z": 0.0, "n_tokens": 0, "green_count": 0, "green_frac": float("nan")}
    frac = greens / T
    z = (greens - gamma * T) / np.sqrt(T * gamma * (1 - gamma))
    return {"z": float(z), "n_tokens": T, "green_count": greens, "green_frac": float(frac)}


def theoretical_z(deleted_frac: float, T: int, gamma: float = 0.25, delta: float = 2.0, orig_z: float | None = None) -> float:
    """Expected z after randomly replacing a fraction p of tokens (each replacement is green w.p. gamma).

    z' = z * (1 - p) if original green rate is unchanged among retained tokens.
    """
    if orig_z is None:
        return float("nan")
    return float(orig_z * (1 - deleted_frac))


def _selftest():
    """Quick test with GPT-2 Chinese (any causal LM works)."""
    import torch

    torch.set_num_threads(8)
    from ..lm import load_gpt2_zh

    tok, model = load_gpt2_zh()
    prompt = "人工智能对未来教育的影响主要体现在以下几个方面："
    ids = tok(prompt, return_tensors="pt")["input_ids"][0].tolist()
    orig_template = tok.chat_template
    # plain continuation without chat template: emulate via apply_chat_template fallback
    msgs = [{"role": "user", "content": prompt}]
    try:
        wm = generate_watermarked(tok, model, msgs, max_new_tokens=60, watermark=True, seed=7)
    except Exception as e:  # tokenizer has no chat template -> manual prompt
        tok.chat_template = "{% for m in messages %}{{ m['content'] }}{% endfor %}"
        wm = generate_watermarked(tok, model, msgs, max_new_tokens=60, watermark=True, seed=7)
        tok.chat_template = orig_template
    print("generated:", wm[:120])
    print("z (watermarked):", detect_z(wm, tok, seed=7))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
