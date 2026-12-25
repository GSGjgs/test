"""Local language-model helpers (CPU).

- GPT-2 Chinese (uer/gpt2-chinese-cluecorpussmall): token-level log-prob / rank / entropy
  features for the perplexity & GLTR-style detectors.
- Qwen2.5-0.5B-Instruct: prompt-based rewriting, synthetic "new-generation" AI samples,
  and watermarked generation.
"""
from __future__ import annotations

import math
import os
import threading
from typing import Any

import numpy as np

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

_CACHE: dict[str, Any] = {}
_LOCK = threading.Lock()


def _torch():
    import torch

    return torch


def load_causal(path: str, tokenizer_cls: str = "auto"):
    key = f"lm::{path}"
    with _LOCK:
        if key in _CACHE:
            return _CACHE[key]
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32)
    model.eval()
    _CACHE[key] = (tok, model)
    return tok, model


def load_gpt2_zh():
    return load_causal("models/gpt2-chinese")


def load_qwen():
    return load_causal("models/qwen2.5-0.5b-instruct")


def lm_token_features(text: str, tok=None, model=None, max_length: int = 1022) -> dict[str, float]:
    """Token-level statistics of `text` under a causal LM (GPT-2 Chinese).

    Lower NLL / higher top-k rank share => more predictable => more AI-like.
    """
    torch = _torch()
    if tok is None or model is None:
        tok, model = load_gpt2_zh()
    enc = tok(text, return_tensors="pt", truncation=True, max_length=max_length + 2, add_special_tokens=True)
    ids = enc["input_ids"]
    T = ids.shape[1]
    if T < 4:
        return {"n_tokens": float(T), "mean_nll": float("nan"), "median_nll": float("nan"), "std_nll": float("nan"),
                "perplexity": float("nan"), "mean_logprob": float("nan"), "frac_top10": float("nan"),
                "frac_top100": float("nan"), "frac_top1000": float("nan"), "mean_log_rank": float("nan"),
                "token_nll_cv": float("nan"), "chunk_burstiness": float("nan"), "mean_entropy": float("nan")}
    with torch.no_grad():
        logits = model(ids).logits[0, :-1].float()  # (T-1, V)
        targets = ids[0, 1:]
        logprobs = torch.log_softmax(logits, dim=-1)
        tok_lp = logprobs[torch.arange(T - 1), targets]
        nll = -tok_lp
        target_logits = logits[torch.arange(T - 1), targets].unsqueeze(1)
        ranks = (logits > target_logits).sum(dim=1)  # 0-based rank
        probs = logprobs.exp()
        entropy = -(probs * logprobs).sum(dim=-1)

    nll_np = nll.numpy()
    ranks_np = ranks.numpy()
    n_tok = float(T - 1)
    chunks = [nll_np[i : i + 10].mean() for i in range(0, len(nll_np) - 9, 10)]
    chunk_burst = float(np.std(chunks) / max(np.mean(chunks), 1e-6)) if len(chunks) >= 3 else float("nan")
    return {
        "n_tokens": n_tok,
        "mean_nll": float(nll_np.mean()),
        "median_nll": float(np.median(nll_np)),
        "std_nll": float(nll_np.std()),
        "perplexity": float(min(math.exp(min(nll_np.mean(), 20.0)), 1e6)),
        "mean_logprob": float(-nll_np.mean()),
        "frac_top10": float((ranks_np < 10).mean()),
        "frac_top100": float((ranks_np < 100).mean()),
        "frac_top1000": float((ranks_np < 1000).mean()),
        "mean_log_rank": float(np.log1p(ranks_np).mean()),
        "token_nll_cv": float(nll_np.std() / max(nll_np.mean(), 1e-6)),
        "chunk_burstiness": chunk_burst,
        "mean_entropy": float(entropy.mean().item()),
    }


# ---------------------------------------------------------------------------
# Qwen chat helpers
# ---------------------------------------------------------------------------
def _render_chat(tok, messages: list[dict], add_generation_prompt: bool = True) -> str:
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=add_generation_prompt)


def qwen_chat(messages: list[dict], max_new_tokens: int = 400, temperature: float = 0.8, top_p: float = 0.9,
              seed: int | None = None, repetition_penalty: float = 1.05) -> str:
    """Chat completion with a local Qwen2.5-0.5B-Instruct (CPU)."""
    torch = _torch()
    tok, model = load_qwen()
    if seed is not None:
        torch.manual_seed(seed)
    prompt = _render_chat(tok, messages)
    inputs = tok(prompt, return_tensors="pt")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=temperature > 0,
            temperature=max(temperature, 1e-4),
            top_p=top_p,
            top_k=0,
            repetition_penalty=repetition_penalty,
            pad_token_id=tok.eos_token_id,
        )
    new = out[0, inputs["input_ids"].shape[1] :]
    text = tok.decode(new, skip_special_tokens=True).strip()
    return _clean_generation(text)


def _clean_generation(text: str) -> str:
    """Strip chat-template remnants / role prefixes some small models leak."""
    for marker in ("<|im_end|>", "<|endoftext|>"):
        text = text.split(marker)[0]
    text = text.strip()
    for prefix in ("assistant\n", "assistant:", "回答：", "改写后的文本：", "改写：", "正文："):
        if text.startswith(prefix):
            text = text[len(prefix) :].strip()
    return text


REWRITE_PROMPTS = {
    # "去 AI 味" prompt: the most common real-world evasion attempt.
    "deai": (
        "下面这段文字有点“AI 味”，请把它改写得更像普通人随手写的中文回答。\n"
        "要求：\n"
        "1. 保留原意和关键信息，不新增事实；\n"
        "2. 句子长短错落，语气自然口语化，可以带一点个人看法；\n"
        "3. 不要用“首先、其次、此外、综上所述、值得注意的是”这类模板词；\n"
        "4. 直接输出改写后的正文，不要任何解释。\n\n"
        "原文：\n{text}"
    ),
    # Neutral paraphrase control (same length budget, no style instruction).
    "paraphrase": (
        "请用不同的说法重写下面这段话，保持原意和关键信息不变，直接输出重写后的正文，不要解释。\n\n原文：\n{text}"
    ),
}


def rewrite_with_qwen(text: str, mode: str = "deai", seed: int = 42, max_new_tokens: int | None = None) -> str:
    tok, _ = load_qwen()
    prompt = REWRITE_PROMPTS[mode].format(text=text)
    messages = [
        {"role": "system", "content": "你是一名中文写作风格编辑。"},
        {"role": "user", "content": prompt},
    ]
    if max_new_tokens is None:
        max_new_tokens = int(min(700, max(120, len(text) * 2.2 + 40)))
    return qwen_chat(messages, max_new_tokens=max_new_tokens, temperature=0.8, top_p=0.9, seed=seed)
