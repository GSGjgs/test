"""Rule-based "de-AI-flavor" (去 AI 味) style editor — core of the auxiliary tool.

Design principles
-----------------
1. Meaning-preserving: only style-level surface edits (discourse markers, sentence
   rhythm, punctuation, modest personal voice), never new facts.
2. Deterministic & auditable: every edit is recorded (op, before, after) so the
   tool can emit a sidecar transformation log instead of silently laundering text.
3. Configurable strength: light / medium / strong.

This module is used both by the CLI/assistant and by the evasion experiments
(so the exact same algorithm is evaluated in the report).
"""
from __future__ import annotations

import random
import re
from collections import Counter
from dataclasses import dataclass, field

# ---------------------------------------------------------------------------
# Phrase-level substitutions: formal / template AI phrasing -> colloquial Chinese
# ---------------------------------------------------------------------------
# (a) Only rewritten when they appear at a sentence / paragraph start (optionally + comma).
#     Restricting to sentence starts avoids breaking mid-sentence uses such as "可能因此失去…".
_START_PHRASES = {
    "值得注意的是": "有意思的是",
    "需要注意的是": "要留意的是",
    "需要指出的是": "得说一句",
    "综上所述": "所以说",
    "总而言之": "反正",
    "总的来说": "总体看",
    "由此可见": "这么看",
    "具体来说": "具体说",
    "具体而言": "具体说",
    "与此同时": "同时",
    "首先": "先说",
    "其次": "然后",
    "再次": "再说",
    "此外": "另外",
    "然而": "不过",
    "因此": "所以",
    "例如": "比如",
}
_START_RE = re.compile(
    r"(^|[。！？；;：\n]\s*)(" + "|".join(sorted(_START_PHRASES, key=len, reverse=True)) + r")([，,])?"
)

# (b) Safe to rewrite anywhere (lexical / register substitutions that do not depend on position).
PHRASE_MAP: dict[str, str] = {
    "与此同时": "同时",
    "从而": "这样也能",
    "以及": "和",
    "并且": "而且",
    "能够": "能",
    "至关重要": "很关键",
    "不可或缺": "少不了",
    "赋能": "帮忙",
    "助力": "帮忙",
    "致力于": "一直在做",
    "旨在": "就是想",
    "彰显": "体现出",
    "凸显": "显出",
    "显著": "明显",
    "全方位": "各方面",
    "多元化": "多样化",
    "进一步": "再",
    "切实": "真正",
    "聚焦": "关注",
    "深入探讨": "好好聊",
    "深入分析": "好好分析",
    "具有重要意义": "挺有意义",
    "扮演着重要角色": "作用不小",
    "发挥着重要作用": "作用很大",
    "发挥着关键作用": "作用很关键",
    "在一定程度上": "多少",
    "为了更好地": "为了",
    "例如": "比如",
    "十分": "挺",
    "非常": "挺",
    "极为": "特别",
    "相对于": "比起",
    "借助于": "靠着",
}

# Regex ops: (name, pattern, replacement, weight)
REGEX_OPS: list[tuple[str, str, str, float]] = [
    ("进行+动词去格式化", r"进行([\u4e00-\u9fff]{2})(?=[。，、；\s]|$)", r"\1", 0.7),
    ("可以→能", r"可以", "能", 0.45),
    ("但是→不过", r"但是", "不过", 0.7),
    ("由于→因为", r"由于", "因为", 0.5),
    ("如果…那么句式", r"如果([^，。；！？]{1,22})[，,]?\s*那么", r"要是\1，那", 0.6),
    ("无需→不用", r"无需", "不用", 0.6),
    ("是否→是不是", r"是否", "是不是", 0.5),
    ("以及→和(重复清理)", r"和和", "和", 0.9),
]

FILLERS = ["其实，", "说实话，", "我觉得，", "怎么说呢，", "简单说，", "说白了，"]
_CONNECTIVE_START = re.compile(r"^(另外|不过|所以|然后|先说|再说|而且|同时|其实|当然|比如|因此|但是|总之|最后|一方面|另一方面|总体|这么看|反正|首先|其次|此外|然而|值得|需要|要留意|有意思|换句话说)")
TAILS = ["大概就是这样。", "差不多就是这样。", "希望对你有点帮助。", "反正大概就这些。", ""]
HEDGE_RE = re.compile(r"(^|[。！？]\s*)(这|它|这样|这种)")


@dataclass
class Edit:
    op: str
    before: str
    after: str


@dataclass
class HumanizeResult:
    text: str
    edits: list[Edit] = field(default_factory=list)

    @property
    def n_edits(self) -> int:
        return len(self.edits)


STRENGTH = {
    # phrase probability multiplier, sentence split prob, list/punct probs, voice probs
    "light": dict(phrase=0.55, split=0.0, semi=0.3, filler=0.0, tail=0.0, particle=0.0, drop_period=0.0, merge=0.0),
    "medium": dict(phrase=0.85, split=0.25, semi=0.5, filler=0.35, tail=0.3, particle=0.12, drop_period=0.25, merge=0.2),
    "strong": dict(phrase=1.0, split=0.5, semi=0.7, filler=0.55, tail=0.5, particle=0.22, drop_period=0.45, merge=0.35),
}


def _split_keep(text: str) -> list[str]:
    """Split into sentence-ish segments keeping delimiters."""
    parts = re.split(r"(?<=[。！？!?；;])", text)
    return [p for p in parts if p]


def _start_phrase_pass(text: str, prob: float, rng: random.Random, edits: list[Edit]) -> str:
    def _sub(m):
        pre, kw, comma = m.group(1), m.group(2), m.group(3)
        if rng.random() >= prob:
            return m.group(0)
        dst = _START_PHRASES[kw]
        out = f"{pre}{dst}{'，' if comma else ''}"
        edits.append(Edit(f"phrase:{kw}→{dst}", m.group(0).strip(), out.strip()))
        return out

    return _START_RE.sub(_sub, text)


def _phrase_pass(text: str, prob: float, rng: random.Random, edits: list[Edit]) -> str:
    text = _start_phrase_pass(text, prob, rng, edits)
    for src in sorted(PHRASE_MAP, key=len, reverse=True):
        dst = PHRASE_MAP[src]
        if src == dst or src not in text:
            continue
        out, n = [], 0
        i = 0
        while True:
            j = text.find(src, i)
            if j < 0:
                out.append(text[i:])
                break
            out.append(text[i:j])
            if rng.random() < prob:
                out.append(dst)
                n += 1
            else:
                out.append(src)
            i = j + len(src)
        new = "".join(out)
        if n:
            edits.append(Edit(f"phrase:{src}→{dst}", src, dst))
        text = new
    # punctuation cleanups after replacement
    text = text.replace("，，", "，").replace("，。", "。").replace("。，", "。")
    return text


def _regex_pass(text: str, prob: float, rng: random.Random, edits: list[Edit]) -> str:
    for name, pat, repl, w in REGEX_OPS:
        rx = re.compile(pat)

        def _sub(m):
            if rng.random() < prob * w:
                s = m.expand(repl)
                edits.append(Edit(f"regex:{name}", m.group(0), s))
                return s
            return m.group(0)

        text = rx.sub(_sub, text)
    return text


def _punctuation_pass(text: str, cfg: dict, rng: random.Random, edits: list[Edit]) -> str:
    # semicolons -> periods
    if "；" in text and rng.random() < cfg["semi"]:
        n = text.count("；")
        text = text.replace("；", "。")
        edits.append(Edit("punct:；→。", "；" * n, "。" * n))

    segs = _split_keep(text)
    out: list[str] = []
    for seg in segs:
        body = seg.rstrip("。！？!?；;")
        end = seg[len(body) :]
        if end in ("。", "；", ";") and len(body) >= 32 and rng.random() < cfg["split"]:
            # split at a comma nearest to the middle (and not too close to edges)
            commas = [m.start() for m in re.finditer("，", body)]
            subordinate = re.match(r"^(随着|如果|要是|虽然|尽管|因为|由于|通过|为了|作为|当|对于|关于|在|对|据|根据|既要|不但|不仅|无论|不管|即使|一旦|只有|只要)", body)
            if commas and not subordinate:
                mid = len(body) / 2
                pos = min(commas, key=lambda p: abs(p - mid))
                cont = body[pos + 1 : pos + 3]
                if 10 <= pos <= len(body) - 8 and cont not in ("甚至", "并且", "而且", "以及", "从而", "进而", "同时", "也要", "还要", "又要", "才能", "才会", "以便", "以免"):
                    body = body[:pos] + "。" + body[pos + 1 :]
                    edits.append(Edit("rhythm:长句拆分", seg[:18] + "…", body[:36] + "…"))
        out.append(body + end)

    # merge two adjacent very short declarative sentences with a comma
    if cfg["merge"] > 0 and len(out) >= 2:
        merged: list[str] = []
        i = 0
        while i < len(out):
            if (
                i + 1 < len(out)
                and out[i].endswith("。")
                and out[i + 1].endswith("。")
                and 4 <= len(out[i]) <= 14
                and 4 <= len(out[i + 1]) <= 14
                and rng.random() < cfg["merge"]
            ):
                new = out[i][:-1] + "，" + out[i + 1]
                edits.append(Edit("rhythm:短句合并", out[i] + out[i + 1], new))
                merged.append(new)
                i += 2
            else:
                merged.append(out[i])
                i += 1
        out = merged
    return "".join(out)


def _voice_pass(text: str, cfg: dict, rng: random.Random, edits: list[Edit]) -> str:
    if cfg["filler"] > 0:
        segs = _split_keep(text)
        # candidate sentence starts (not the first, prefer after newline)
        cand = [
            i
            for i in range(1, len(segs))
            if len(segs[i].strip()) >= 6
            and not segs[i].lstrip().startswith(("“", '"', "（", "("))
            and not _CONNECTIVE_START.match(segs[i].lstrip())
        ]
        rng.shuffle(cand)
        k = min(len(cand), 2 if cfg["filler"] < 0.5 else 3)
        used = 0
        for i in sorted(cand):
            if used >= k:
                break
            if rng.random() < cfg["filler"]:
                filler = rng.choice(FILLERS)
                segs[i] = filler + segs[i].lstrip()
                edits.append(Edit(f"voice:插入口语标记({filler})", segs[i][len(filler) : len(filler) + 12], filler + "…"))
                used += 1
        text = "".join(segs)

    if cfg["particle"] > 0:
        segs = _split_keep(text)
        n_particles = 0
        for i, seg in enumerate(segs):
            if n_particles >= 1:
                break
            if seg.endswith("。") and 8 <= len(seg) <= 26 and re.search(r"(是|有|会|要|能|挺|很|该|得|需要)", seg):
                if rng.random() < cfg["particle"]:
                    new = seg[:-1] + "吧。"
                    edits.append(Edit("voice:句末语气词", seg, new))
                    segs[i] = new
                    n_particles += 1
        text = "".join(segs)

    if cfg["drop_period"] > 0 and text.endswith("。") and rng.random() < cfg["drop_period"]:
        edits.append(Edit("punct:去掉句末句号", text[-12:], text[-12:-1]))
        text = text[:-1]

    if cfg["tail"] > 0 and len(text) >= 60 and rng.random() < cfg["tail"]:
        tail = rng.choice(TAILS)
        if tail and not text.endswith(tail):
            sep = "" if text.endswith(("。", "！", "？", "…", "!", "?")) else "。"
            text = text + sep + tail
            edits.append(Edit("voice:口语结尾", "(末尾)", sep + tail))
    return text


def humanize(text: str, strength: str = "medium", seed: int = 42) -> HumanizeResult:
    """Apply a stochastic-but-seeded sequence of style edits."""
    if strength not in STRENGTH:
        raise ValueError(f"strength must be one of {list(STRENGTH)}")
    cfg = STRENGTH[strength]
    rng = random.Random(seed ^ ((list(STRENGTH).index(strength) + 1) * 1000003))
    edits: list[Edit] = []
    out = text.strip()
    out = _phrase_pass(out, cfg["phrase"], rng, edits)
    out = _regex_pass(out, cfg["phrase"], rng, edits)
    out = _punctuation_pass(out, cfg, rng, edits)
    out = _voice_pass(out, cfg, rng, edits)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\n{3,}", "\n\n", out).strip()
    return HumanizeResult(text=out, edits=edits)


# ---------------------------------------------------------------------------
# Diagnostics ("AI 味" report) used by the assistant before rewriting
# ---------------------------------------------------------------------------
DIAG_PATTERNS = {
    "模板连接词": r"首先|其次|再次|此外|另外|总之|综上所述|值得注意的是|需要注意的是|总的来说|由此可见|总而言之|值得一提的是",
    "总结/收尾套话": r"综上所述|总而言之|总的来说|总体而言|总之",
    "AI 高频词": r"赋能|助力|深入探讨|至关重要|不可或缺|广泛关注|日益|显著|全方位|多元化|多维度|深层次|切实|聚焦|彰显|凸显|具有重要意义",
    "正式书面表达": r"能够|可以|进行|以及|并且|从而|因此|然而|是否|由于|通过",
}
SENT_SPLIT = re.compile(r"(?<=[。！？!?])|\n+")


def analyze(text: str) -> dict:
    """Cheap heuristic diagnostic of 'AI flavor' (no model needed)."""
    t = text.strip()
    sents = [s for s in SENT_SPLIT.split(t) if s and s.strip()]
    lens = [len(s) for s in sents] or [len(t)]
    mean = sum(lens) / len(lens)
    var = sum((x - mean) ** 2 for x in lens) / len(lens)
    cv = (var**0.5) / max(mean, 1e-6)
    flags = []
    counts = {}
    for name, pat in DIAG_PATTERNS.items():
        hits = re.findall(pat, t)
        counts[name] = len(hits)
        if hits:
            flags.append({"type": name, "count": len(hits), "examples": list(dict.fromkeys(hits))[:6]})
    if len(sents) >= 3 and cv < 0.32:
        flags.append({"type": "句长过于均匀", "count": len(sents), "detail": f"句长变异系数 CV={cv:.2f}（人类随意写作通常 >0.4）"})
    if len(sents) >= 4 and all(18 <= l <= 40 for l in lens):
        flags.append({"type": "句长集中在 18–40 字", "count": len(sents), "detail": "缺少短句与长句的错落"})
    long_ratio = sum(1 for l in lens if l >= 40) / len(lens)
    if long_ratio > 0.4:
        flags.append({"type": "长句比例偏高", "count": round(long_ratio, 2), "detail": "长句多，读起来像说明文"})
    if not re.search(r"我|咱|你", t):
        flags.append({"type": "缺少人称与对话感", "count": 0, "detail": "全文没有第一/第二人称"})
    if not re.search(r"[呢吧啊呀嘛哦哈啦]|[！!]|…", t):
        flags.append({"type": "缺少语气与情绪标记", "count": 0, "detail": "没有语气词、感叹号或省略号"})

    suggestions = []
    if counts.get("模板连接词", 0) >= 2:
        suggestions.append("把“首先/其次/此外/综上所述”之类的连接词换成口语里的“先说/然后/另外/所以说”，或直接删掉。")
    if counts.get("AI 高频词", 0) >= 2:
        suggestions.append("把“赋能/助力/至关重要/全方位”等大词换成日常说法（帮忙、很关键、各方面）。")
    if len(sents) >= 3 and cv < 0.32:
        suggestions.append("主动打乱句长：把一两个长句在逗号处断开，把相邻的两个短句用逗号连起来。")
    if not re.search(r"我|咱|你", t):
        suggestions.append("适当加一点个人视角（“我觉得/其实/说实话”），但别硬编事实。")
    if not suggestions:
        suggestions.append("整体已经比较自然，只需少量措辞微调。")
    return {
        "n_chars": len(t),
        "n_sentences": len(sents),
        "sentence_len_mean": round(mean, 1),
        "sentence_len_std": round(var**0.5, 1),
        "sentence_len_cv": round(cv, 2),
        "pattern_counts": counts,
        "flags": flags,
        "suggestions": suggestions,
    }


TRANSFORMATION_NOTE = (
    "本文件由“去 AI 味”写作辅助工具做过风格编辑（仅调整连接词、句长、标点与语气，未改动事实）。"
    "为保持学术诚信与可追溯性，编辑记录保存在同名 .editlog.json 中，请在提交时如实说明 AI 辅助范围。"
)
