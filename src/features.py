"""Interpretable stylometric features for Chinese text (no model required).

Every feature is designed to capture a dimension on which LLM-generated Chinese
tends to differ from human writing: rhythmic uniformity, template discourse
markers, lexical diversity, punctuation habits, personal voice, etc.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict

import jieba

jieba.setLogLevel(60)

_SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")
_LIST_LINE = re.compile(r"^\s*(?:\d+[\.、\)]|[（(]\d+[）)]|[-*•·]|[一二三四五六七八九十]+[、.])\s*", re.M)
_TOKEN_RE = re.compile(r"[\u4e00-\u9fff]|[A-Za-z]+|\d+")

CONNECTIVES = (
    "首先|其次|再次|最后|此外|另外|总之|综上所述|值得注意的是|需要注意的是|总的来说|由此可见|"
    "然而|因此|同时|不仅如此|更重要的是|一方面|另一方面|与此同时|换句话说|例如|比如|"
    "与此同时|除此之外|在此基础上|总而言之|值得一提的是"
)
AI_WORDS = (
    "赋能|助力|深入|旨在|致力于|至关重要|不可或缺|广泛关注|日益|显著|有效|全面|系统|"
    "关键|核心|重要|提升|优化|促进|推动|实现|确保|提供|具有重要意义|发挥|构建|打造|"
    "多元化|深层次|全方位|多维度|持续|进一步|切实|扎实|着力|聚焦|彰显|凸显"
)
ORDINALS = r"第一|第二|第三|其一|其二|其三|首先|其次|再次|最后"
SUMMARY = r"总之|综上|总而言之|总的来说|综上所述|总体而言"
NOTEWORTHY = r"值得注意|需要注意的是|需要指出|不容忽视|值得一提的是"
CONTRAST = r"然而|但是|但|不过|却"
CAUSAL = r"因为|由于|所以|因此|因而|从而|导致|使得"
HEDGES = r"可能|大概|也许|或许|应该|估计|说不定|似乎|好像"
INFORMAL = r"其实|说实话|老实说|反正|挺|蛮|特别|超级|搞|弄|啥|咋|哈哈|感觉|挺好玩|真的|确实|一下子|东西"
MODAL = r"[呢吧啊呀嘛哦哈啦呗咯](?![A-Za-z])"
EMOJI = r"\[[^\]]{1,6}\]|[\U0001F300-\U0001FAFF]|哈哈{2,}|嘿嘿|呵呵"
FIRST_PERSON = r"我|我们|咱|咱们|本人"
SECOND_PERSON = r"你|您"

_PROTECTED_PATTERNS = [re.compile(p) for p in (CONNECTIVES, AI_WORDS, ORDINALS, SUMMARY, NOTEWORTHY, CONTRAST, CAUSAL, HEDGES, INFORMAL, FIRST_PERSON, SECOND_PERSON)]


def split_sentences(text: str) -> list[str]:
    parts = [p.strip() for p in _SENT_SPLIT.split(text) if p and p.strip()]
    return parts


def _rate(pattern: str, text: str, per: float = 100.0) -> float:
    n = len(re.findall(pattern, text))
    return n * per / max(len(text), 1)


def _entropy(counts) -> float:
    total = sum(counts)
    if total <= 0:
        return 0.0
    return -sum((c / total) * math.log(c / total + 1e-12) for c in counts if c > 0)


def tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut(text) if t.strip()]


def extract_features(text: str) -> Dict[str, float]:
    t = text or ""
    n = max(len(t), 1)
    sents = split_sentences(t)
    slens = [len(s) for s in sents] or [len(t)]
    mean_sl = sum(slens) / len(slens)
    std_sl = (sum((x - mean_sl) ** 2 for x in slens) / len(slens)) ** 0.5
    paras = [p for p in t.split("\n") if p.strip()]
    toks = tokenize(t)
    n_tok = max(len(toks), 1)
    tok_counts = Counter(toks)
    han = len(re.findall(r"[\u4e00-\u9fff]", t))
    digits = len(re.findall(r"\d", t))
    latin = len(re.findall(r"[A-Za-z]", t))
    n_chars_nospace = max(len(re.sub(r"\s", "", t)), 1)

    # sentence-length histogram entropy across 5 bins
    bins = [0, 0, 0, 0, 0]
    for x in slens:
        if x <= 10:
            bins[0] += 1
        elif x <= 20:
            bins[1] += 1
        elif x <= 30:
            bins[2] += 1
        elif x <= 50:
            bins[3] += 1
        else:
            bins[4] += 1
    used_bins = sum(1 for b in bins if b > 0)

    # repetition: char 4-grams
    grams = [t[i : i + 4] for i in range(max(0, len(t) - 3))]
    gram_counts = Counter(grams)
    repeated_gram_ratio = (sum(c for c in gram_counts.values() if c > 1) / max(len(grams), 1)) if grams else 0.0

    # adjacent sentence content overlap (jieba content tokens, len>=2, non punctuation)
    def content(s):
        return {w for w in jieba.lcut(s) if len(w) >= 2 and re.search(r"[\u4e00-\u9fffA-Za-z]", w)}

    overlaps = []
    prev = None
    for s in sents:
        cur = content(s)
        if prev is not None and (cur or prev):
            inter = len(cur & prev)
            union = max(len(cur | prev), 1)
            overlaps.append(inter / union)
        prev = cur

    top10_share = sum(c for _, c in tok_counts.most_common(10)) / n_tok

    feats = {
        # ---- structure / rhythm ----
        "log_chars": math.log1p(len(t)),
        "n_paragraphs": float(len(paras)),
        "log_n_sentences": math.log1p(len(sents)),
        "sent_len_mean": mean_sl,
        "sent_len_std": std_sl,
        "sent_len_cv": std_sl / max(mean_sl, 1e-6),
        "sent_len_max_ratio": max(slens) / max(mean_sl, 1e-6),
        "sent_short_ratio": sum(1 for x in slens if x <= 10) / len(slens),
        "sent_long_ratio": sum(1 for x in slens if x >= 35) / len(slens),
        "sent_len_entropy": _entropy(bins),
        "sent_len_bins_used": float(used_bins),
        "newline_density": t.count("\n") / n,
        "list_marker_rate": len(_LIST_LINE.findall(t)) * 100 / n,
        "colon_eol_rate": len(re.findall(r"[：:]\s*\n", t)) * 100 / n,
        # ---- punctuation ----
        "comma_rate": t.count("，") * 100 / n + t.count(",") * 100 / n,
        "period_rate": t.count("。") * 100 / n,
        "enum_comma_rate": t.count("、") * 100 / n,
        "question_rate": (t.count("？") + t.count("?")) * 100 / n,
        "exclam_rate": (t.count("！") + t.count("!")) * 100 / n,
        "semicolon_rate": (t.count("；") + t.count(";")) * 100 / n,
        "colon_rate": (t.count("：") + t.count(":")) * 100 / n,
        "quote_rate": sum(t.count(c) for c in "“”\"") * 100 / n,
        "ellipsis_rate": (len(re.findall(r"…+|\.{3,}", t))) * 100 / n,
        "dash_rate": (t.count("——") + t.count("--")) * 100 / n,
        "paren_rate": sum(t.count(c) for c in "（）()") * 100 / n,
        "book_title_rate": sum(t.count(c) for c in "《》") * 100 / n,
        "punct_diversity": float(sum(1 for c in "，。、？！；：""''“”（）《》—…" if c in t)),
        "punct_per_sentence": sum(1 for c in t if c in "，。、？！；：") / len(sents),
        # ---- template / discourse ----
        "connective_rate": _rate(CONNECTIVES, t),
        "ai_word_rate": _rate(AI_WORDS, t),
        "ordinal_rate": _rate(ORDINALS, t),
        "summary_rate": _rate(SUMMARY, t),
        "noteworthy_rate": _rate(NOTEWORTHY, t),
        "contrast_rate": _rate(CONTRAST, t),
        "causal_rate": _rate(CAUSAL, t),
        "de_rate": t.count("的") * 100 / n,
        "jinxing_rate": t.count("进行") * 100 / n,
        "nenggou_rate": (t.count("能够") + t.count("可以")) * 100 / n,
        "yiqi_rate": t.count("以及") * 100 / n,
        # ---- voice / informality ----
        "first_person_rate": _rate(FIRST_PERSON, t),
        "second_person_rate": _rate(SECOND_PERSON, t),
        "modal_particle_rate": len(re.findall(MODAL, t)) * 100 / n,
        "hedge_rate": _rate(HEDGES, t),
        "informal_rate": _rate(INFORMAL, t),
        "emoji_rate": len(re.findall(EMOJI, t)) * 100 / n,
        "sentence_final_particle": sum(1 for s in sents if re.search(r"[呢吧啊呀嘛哦哈啦呗咯][。！？!?…]*$", s)) / len(sents),
        # ---- lexical ----
        "ttr": len(tok_counts) / n_tok,
        "hapax_ratio": sum(1 for c in tok_counts.values() if c == 1) / n_tok,
        "top10_token_share": top10_share,
        "avg_token_len": sum(len(x) for x in toks) / n_tok,
        "unique_char_ratio": len(set(t)) / n,
        "digit_rate": digits * 100 / n,
        "latin_rate": latin * 100 / n,
        "han_ratio": han / n_chars_nospace,
        "repeated_gram4_ratio": repeated_gram_ratio,
        "adjacent_sent_overlap": sum(overlaps) / len(overlaps) if overlaps else 0.0,
        "ends_with_period": float(t.rstrip().endswith(("。", "！", "？", ".", "!", "?"))),
        "has_question": float("？" in t or "?" in t),
    }
    return feats


def feature_names() -> list[str]:
    return list(extract_features("这是一个用于获取特征名称的示例句子。它包含两个句子。").keys())


def feature_vector(text: str) -> list[float]:
    f = extract_features(text)
    return [float(f[k]) for k in FEATURE_NAMES]


FEATURE_NAMES: list[str] = feature_names()

FEATURE_GROUPS = {
    "rhythm": ["sent_len_mean", "sent_len_std", "sent_len_cv", "sent_len_max_ratio", "sent_short_ratio", "sent_long_ratio", "sent_len_entropy", "sent_len_bins_used"],
    "structure": ["log_chars", "n_paragraphs", "log_n_sentences", "newline_density", "list_marker_rate", "colon_eol_rate"],
    "punctuation": ["comma_rate", "period_rate", "enum_comma_rate", "question_rate", "exclam_rate", "semicolon_rate", "colon_rate", "quote_rate", "ellipsis_rate", "dash_rate", "paren_rate", "book_title_rate", "punct_diversity", "punct_per_sentence"],
    "template": ["connective_rate", "ai_word_rate", "ordinal_rate", "summary_rate", "noteworthy_rate", "contrast_rate", "causal_rate", "de_rate", "jinxing_rate", "nenggou_rate", "yiqi_rate"],
    "voice": ["first_person_rate", "second_person_rate", "modal_particle_rate", "hedge_rate", "informal_rate", "emoji_rate", "sentence_final_particle"],
    "lexical": ["ttr", "hapax_ratio", "top10_token_share", "avg_token_len", "unique_char_ratio", "digit_rate", "latin_rate", "han_ratio", "repeated_gram4_ratio", "adjacent_sent_overlap", "ends_with_period", "has_question"],
}


def grouped_coefficients(coef: dict[str, float]) -> dict[str, float]:
    """Sum of standardized log-odds contributions per feature group."""
    out = {}
    for g, names in FEATURE_GROUPS.items():
        out[g] = float(sum(coef.get(n, 0.0) for n in names))
    return out
