"""Command-line interface of the "去 AI 味" writing assistant + adjudication helper.

Usage examples
--------------
  python -m src.cli analyze essay.txt
  python -m src.cli rewrite essay.txt --strength medium -o essay.revised.txt
  python -m src.cli score essay.txt
  python -m src.cli triage evidence.json

Design: every rewrite writes a sidecar `.editlog.json` recording all edits and a transparency
notice, so the tool supports *style improvement with disclosure* rather than concealed evasion.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
from pathlib import Path

from .common import RESULTS, read_json
from .humanizer import TRANSFORMATION_NOTE, analyze, humanize


def _read(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    return Path(path).read_text(encoding="utf-8")


def _force_utf8():
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def cmd_analyze(args):
    text = _read(args.file)
    rep = analyze(text)
    print("=" * 60)
    print("【AI 味 · 风格诊断报告】（启发式，仅作写作参考）")
    print("=" * 60)
    print(f"字数: {rep['n_chars']}  句数: {rep['n_sentences']}  平均句长: {rep['sentence_len_mean']}  句长标准差: {rep['sentence_len_std']}  CV: {rep['sentence_len_cv']}")
    print("\n模式命中:")
    for k, v in rep["pattern_counts"].items():
        print(f"  - {k}: {v}")
    print("\n提示:")
    for f in rep["flags"]:
        print(f"  • {f['type']}：{f.get('detail') or '、'.join(f.get('examples', []))}")
    print("\n修改建议:")
    for s in rep["suggestions"]:
        print(f"  → {s}")
    if getattr(args, "json", False):
        print(json.dumps(rep, ensure_ascii=False, indent=2))


def cmd_rewrite(args):
    text = _read(args.file)
    res = humanize(text, strength=args.strength, seed=args.seed)
    out_path = Path(args.output) if args.output else None
    if out_path:
        out_path.write_text(res.text, encoding="utf-8")
        log = {
            "tool": "ai-flavor-writing-assistant",
            "version": "0.1",
            "timestamp": dt.datetime.now().isoformat(timespec="seconds"),
            "source_file": args.file,
            "output_file": str(out_path),
            "strength": args.strength,
            "seed": args.seed,
            "n_edits": res.n_edits,
            "edits": [e.__dict__ for e in res.edits],
            "diagnosis_before": analyze(text),
            "diagnosis_after": analyze(res.text),
            "transparency_notice": TRANSFORMATION_NOTE,
            "disclaimer": "本工具只做表达层面的风格编辑，不改变事实；请遵守课程/机构的 AI 使用规定并如实披露。",
        }
        log_path = out_path.with_suffix(out_path.suffix + ".editlog.json")
        log_path.write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已写出: {out_path}  (共 {res.n_edits} 处编辑)")
        print(f"编辑日志: {log_path}")
    else:
        print(res.text)
    print(f"\n[提示] {TRANSFORMATION_NOTE}")
    if args.show_edits:
        for i, e in enumerate(res.edits, 1):
            print(f"{i:2d}. [{e.op}] {e.before!r} -> {e.after!r}")


def cmd_score(args):
    from .detectors.score_all import score_texts, thresholds

    texts = [_read(f) for f in args.files]
    df = score_texts(texts, workers=1, use_neural=True, use_lm=True)
    thr = thresholds()
    cols = {
        "stylometric": ("score_stylo_lr", thr["stylo_lr"]),
        "likelihood": ("score_lm_lr", thr["lm_lr"]),
        "neural": ("score_neural", thr["neural"]),
        "zeroshot": ("score_zeroshot", thr["zeroshot"]),
        "gltr_top10": ("score_gltr", thr["gltr_top10"]),
    }
    from .adjudication import TIER_CN, triage

    for i, row in df.iterrows():
        print(f"\n--- 文本 {i+1} ({len(row['text'])} 字) ---")
        scores = {}
        for fam, (col, t) in cols.items():
            s = float(row[col])
            print(f"  {fam:12s} score={s:8.3f}  thr(FPR5%)={t:8.3f}  {'⚠ 超过' if s > t else '未超过'}")
            if fam in ("stylometric", "likelihood", "neural"):
                scores[fam] = s
        r = triage(detector_scores=scores, detector_thresholds={k: thr[{"stylometric": "stylo_lr", "likelihood": "lm_lr", "neural": "neural"}[k]] for k in scores})
        print(f"  → 仅基于检测信号的分诊层级: {r.tier}（{TIER_CN[r.tier]}）；" + ("；".join(r.notes) if r.notes else "检测分数不能单独支持任何诚信认定。"))


def cmd_triage(args):
    from .adjudication import triage

    ev = read_json(args.file)
    r = triage(**ev)
    print(json.dumps(r.to_dict(), ensure_ascii=False, indent=2))


def main(argv=None):
    _force_utf8()
    ap = argparse.ArgumentParser(prog="ai-flavor-assistant", description="“去 AI 味”写作辅助与检测分诊工具")
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("analyze", help="诊断文本的 AI 味风格特征")
    a.add_argument("file")
    a.add_argument("--json", action="store_true")
    a.set_defaults(func=cmd_analyze)

    r = sub.add_parser("rewrite", help="规则化风格改写（可审计，生成 .editlog.json）")
    r.add_argument("file")
    r.add_argument("-o", "--output")
    r.add_argument("--strength", choices=["light", "medium", "strong"], default="medium")
    r.add_argument("--seed", type=int, default=42)
    r.add_argument("--show-edits", action="store_true")
    r.set_defaults(func=cmd_rewrite)

    s = sub.add_parser("score", help="运行多检测器并给出仅检测信号下的分诊建议")
    s.add_argument("files", nargs="+")
    s.set_defaults(func=cmd_score)

    t = sub.add_parser("triage", help="多源证据融合研判（JSON 输入）")
    t.add_argument("file")
    t.set_defaults(func=cmd_triage)

    args = ap.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
