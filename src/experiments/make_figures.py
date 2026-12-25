"""Generate all report figures from experiment outputs.

Run: python -m src.experiments.make_figures
"""
from __future__ import annotations

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from ..common import FIGURES, RESULTS, read_json

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 160
plt.rcParams["savefig.bbox"] = "tight"

PALETTE = ["#3b6ea5", "#e08b3a", "#4c9a6b", "#b5544a", "#7a6bb5", "#8c8c8c"]
METHODS = ["m0_orig", "m1_prompt_deai", "m1p_prompt_para", "m2_light", "m2_medium", "m2_strong", "m3_hybrid", "m4_adaptive"]
MLABEL = {
    "m0_orig": "M0\n原始AI",
    "m1_prompt_deai": "M1\nPrompt去味",
    "m1p_prompt_para": "M1'\n中性复述",
    "m2_light": "M2a\n规则·轻",
    "m2_medium": "M2b\n规则·中",
    "m2_strong": "M2c\n规则·强",
    "m3_hybrid": "M3\n混合",
    "m4_adaptive": "M4\n自适应",
}


def fig_detector_bars():
    s = read_json(RESULTS / "exp1_summary.json")["detectors"]
    order = ["stylometric_lr", "perplexity_zeroshot", "gltr_top10", "lm_feature_lr", "neural_roberta", "stylometric_gbdt"]
    names = ["风格LR", "困惑度零样本", "GLTR top-10", "LM特征LR", "RoBERTa", "风格GBDT"]
    auc = [s[k][f"auc_{k}"] for k in order]
    tpr = [s[k][f"tpr_at_fpr5_{k}"] for k in order]
    tpr1 = [s[k][f"tpr_at_fpr1_{k}"] for k in order]
    y = np.arange(len(order))
    plt.figure(figsize=(7.2, 4.2))
    h = 0.27
    plt.barh(y - h, auc, height=h, color="#3b6ea5", label="AUC")
    plt.barh(y, tpr, height=h, color="#e08b3a", label="TPR @ FPR=5%")
    plt.barh(y + h, tpr1, height=h, color="#4c9a6b", label="TPR @ FPR=1%")
    for i, (a, t) in enumerate(zip(auc, tpr)):
        plt.text(a + 0.008, i - h, f"{a:.3f}", va="center", fontsize=8)
        plt.text(t + 0.008, i, f"{t:.3f}", va="center", fontsize=8)
    plt.yticks(y, names)
    plt.xlim(0, 1.12)
    plt.xlabel("指标值")
    plt.title("图2 六种检测器在 HC3-中文测试集上的表现 (n=600)")
    plt.legend(loc="lower center", bbox_to_anchor=(0.5, -0.33), ncol=3, fontsize=8, frameon=False)
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(FIGURES / "fig2_detector_bars.png")
    plt.close()


def fig_stylo_importance():
    st = read_json(RESULTS / "stylometric_feature_stats.json")
    top = st["top_features"][:14][::-1]
    names = [t[0] if isinstance(t, (list, tuple)) else t["feature"] for t in top]
    vals = [t[1] if isinstance(t, (list, tuple)) else t["coef_std"] for t in top]
    colors = ["#b5544a" if v > 0 else "#3b6ea5" for v in vals]
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.4), gridspec_kw={"width_ratios": [2.3, 1]})
    axes[0].barh(names, vals, color=colors)
    axes[0].axvline(0, color="#444", lw=0.8)
    axes[0].set_title("a) 风格特征 LR：标准化系数 Top-14\n(红=越像AI分越高, 蓝=越像人分越高)", fontsize=9)
    axes[0].tick_params(labelsize=8)
    groups = st["group_contributions"] if "group_contributions" in st else read_json(RESULTS / "stylometric_metrics.json")["group_contributions"]
    gmap = {"lexical": "词汇", "voice": "人称语气", "template": "模板话语", "punctuation": "标点", "structure": "结构", "rhythm": "节奏"}
    gnames = [gmap.get(g, g) for g in groups.keys()]
    gvals = [groups[g] for g in groups.keys()]
    gcolors = ["#b5544a" if v > 0 else "#3b6ea5" for v in gvals]
    axes[1].barh(gnames, gvals, color=gcolors)
    axes[1].axvline(0, color="#444", lw=0.8)
    axes[1].set_title("b) 特征组系数和", fontsize=9)
    axes[1].tick_params(labelsize=8)
    plt.suptitle("图3 风格特征检测器的可解释权重", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig3_stylo_importance.png")
    plt.close()


def fig_evasion():
    df = pd.read_csv(RESULTS / "evasion_scores.csv")
    summ = read_json(RESULTS / "evasion_summary.json")
    methods = [m for m in METHODS if m in set(df.method)]
    detectors = [("score_stylo_lr", "风格LR"), ("score_lm_lr", "LM特征LR"), ("score_neural", "RoBERTa"), ("ens3", "三族平均")]
    human_q95 = summ.get("ensemble_threshold", 0.5)

    # (a) detection rate per method x detector family
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4), gridspec_kw={"width_ratios": [1.55, 1]})
    ax = axes[0]
    x = np.arange(len(methods))
    w = 0.8 / len(detectors)
    for j, (col, name) in enumerate(detectors):
        vals = []
        for m in methods:
            sub = df[df.method == m]
            if col == "ens3":
                vals.append(float((sub[["score_stylo_lr", "score_lm_lr", "score_neural"]].mean(axis=1) > human_q95).mean()) * 100)
            else:
                vals.append(float(summ["methods"][m][{"score_stylo_lr": "stylometric_lr", "score_lm_lr": "lm_feature_lr", "score_neural": "neural_roberta"}[col]]["detection_rate_at_thr"]) * 100)
        ax.bar(x + (j - 1.5) * w, vals, width=w, color=PALETTE[j], label=name)
    ax.set_xticks(x)
    ax.set_xticklabels([MLABEL[m] for m in methods], fontsize=8)
    ax.set_ylabel("检出率 %（高于人类校准阈值）")
    ax.set_title("a) 各规避手段下检测器仍能检出的比例", fontsize=10)
    ax.legend(fontsize=7.2, ncol=2, loc="upper right", framealpha=0.92)
    ax.set_ylim(0, 128)
    ax.grid(axis="y", alpha=0.25)

    # (b) cost-benefit: ensemble evasion vs semantic similarity
    ax = axes[1]
    offs = {
        "m0_orig": (5, 9),
        "m1_prompt_deai": (2, 15),
        "m1p_prompt_para": (0, -14),
        "m2_light": (0, -14),
        "m2_medium": (-16, 14),
        "m2_strong": (6, 4),
        "m3_hybrid": (-36, 11),
        "m4_adaptive": (6, 4),
    }
    for m in methods:
        mm = summ["methods"][m]
        ev = mm["ensemble3"]["evasion_rate"] * 100
        sim = mm.get("sim_char2_cosine", 1.0) * 100 if m != "m0_orig" else 100.0
        ax.scatter(sim, ev, s=58, color=PALETTE[methods.index(m) % len(PALETTE)], zorder=3)
        ax.annotate(
            MLABEL[m].replace("\n", " "),
            (sim, ev),
            textcoords="offset points",
            xytext=offs.get(m, (5, 4)),
            fontsize=7.5,
            arrowprops=dict(arrowstyle="-", lw=0.5, color="#999", shrinkA=0, shrinkB=2)
            if abs(offs.get(m, (0, 0))[1]) > 12
            else None,
        )
    ax.set_xlabel("与原文语义相似度 %（字符 2-gram 余弦）")
    ax.set_ylabel("集成检测器规避率 %")
    ax.set_title("b) 规避收益 vs 语义保真代价", fontsize=10)
    ax.grid(alpha=0.25)
    ax.set_xlim(70, 114)
    ax.set_ylim(-6.5, 31)
    plt.suptitle("图4 “去 AI 味”改写对照实验：检测器检出率与语义代价", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig4_evasion.png")
    plt.close()


def fig_evasion_distribution():
    df = pd.read_csv(RESULTS / "evasion_scores.csv")
    hum = pd.read_csv(RESULTS / "test_all_scores.csv")
    hum = hum[hum.label == 0]
    thr = read_json(RESULTS / "evasion_summary.json")["ensemble_threshold"]
    methods = [m for m in METHODS if m in set(df.method)]
    data = [hum[["score_stylo_lr", "score_lm_lr", "score_neural"]].mean(axis=1).values] + [df[df.method == m][["score_stylo_lr", "score_lm_lr", "score_neural"]].mean(axis=1).values for m in methods]
    labels = ["人类\n(测试集)"] + [MLABEL[m] for m in methods]
    plt.figure(figsize=(10.6, 4.2))
    bp = plt.boxplot(data, patch_artist=True, widths=0.55, showfliers=False)
    for patch, c in zip(bp["boxes"], ["#8c8c8c"] + PALETTE):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    for med in bp["medians"]:
        med.set_color("#222")
    plt.axhline(thr, color="#b5544a", ls="--", lw=1.2)
    plt.text(len(labels) - 0.4, thr + 0.015, "人类 95% 分位阈值", color="#b5544a", fontsize=8, ha="right")
    plt.xticks(range(1, len(labels) + 1), labels, fontsize=8)
    plt.ylabel("三族检测器平均 AI 概率")
    plt.title("图5 不同改写策略下“AI 概率”分布（箱线图）")
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig5_evasion_distribution.png")
    plt.close()


def fig_watermark():
    ws = read_json(RESULTS / "watermark_summary.json")
    gen = [json.loads(l) for l in open(RESULTS / "watermark_generations.jsonl", encoding="utf-8")]
    from ..lm import load_qwen
    from ..detectors.watermark import detect_z

    tok, _ = load_qwen()
    gamma = ws["params"]["gamma"]
    seed = ws["params"]["seed"]
    z_plain = [detect_z(r["text"], tok, gamma=gamma, seed=seed)["z"] for r in gen if r["kind"] == "plain"]
    z_wm = [detect_z(r["text"], tok, gamma=gamma, seed=seed)["z"] for r in gen if r["kind"] == "wm"]

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.2), gridspec_kw={"width_ratios": [1, 1.5]})
    ax = axes[0]
    ax.boxplot([z_plain, z_wm], widths=0.5, patch_artist=True, showfliers=False)
    for patch, c in zip(ax.artists, ["#8c8c8c", "#4c9a6b"]):
        patch.set_facecolor(c)
        patch.set_alpha(0.75)
    for i, zs in enumerate([z_plain, z_wm], 1):
        ax.scatter(np.random.default_rng(0).normal(i, 0.04, len(zs)), zs, s=16, color="#222", alpha=0.6, zorder=3)
    ax.axhline(4.0, color="#b5544a", ls="--", lw=1.1)
    ax.text(0.55, 4.3, "z=4 判定线", color="#b5544a", fontsize=8)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["未加水印", "加水印"], fontsize=9)
    ax.set_ylabel("水印检测 z 分数")
    ax.set_title("a) 水印检出效果（Qwen2.5-0.5B, γ=0.25, δ=2.0）", fontsize=9.5)
    ax.grid(axis="y", alpha=0.25)

    ax = axes[1]
    att = ws["attacks"]
    cols = ["orig", "h_light", "h_medium", "h_strong", "prompt_deai", "sub_10", "sub_20", "sub_30", "sub_40", "sub_50"]
    names = ["原文", "规则·轻", "规则·中", "规则·强", "Prompt改写", "替换10%", "替换20%", "替换30%", "替换40%", "替换50%"]
    means = [att[c]["mean_z"] for c in cols]
    tprs = [att[c]["tpr_z4"] * 100 for c in cols]
    colors = ["#4c9a6b"] * 1 + ["#e08b3a"] * 4 + ["#3b6ea5"] * 5
    ax.bar(range(len(cols)), means, color=colors, alpha=0.85)
    for i, (m, t) in enumerate(zip(means, tprs)):
        ax.text(i, m + 0.15, f"{m:.1f}\n({t:.0f}%)", ha="center", fontsize=7.5)
    ax.set_ylim(0, max(means) * 1.28)
    # theoretical z*(1-p) line for substitution
    z0 = att["orig"]["mean_z"]
    xs = [5, 6, 7, 8, 9]  # positions of sub_10 .. sub_50 in cols
    ps = [0.1, 0.2, 0.3, 0.4, 0.5]
    ax.plot(xs, [z0 * (1 - p) for p in ps], "k--", lw=1.1, label="理论 z·(1−p)")
    ax.axhline(4.0, color="#b5544a", ls=":", lw=1.1)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels(names, fontsize=8, rotation=20)
    ax.set_ylabel("平均 z 分数（括号内为 z>4 检出率）")
    ax.set_title("b) 各种攻击后的水印残留", fontsize=9.5)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.25)
    plt.suptitle("图6 绿名单水印的检测与规避", fontsize=11, y=1.02)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig6_watermark.png")
    plt.close()


def fig_cross_model():
    s = read_json(RESULTS / "synth_summary.json")["per_detector"]
    order = ["stylometric_lr", "perplexity_zeroshot", "gltr_top10", "lm_feature_lr", "neural_roberta"]
    names = ["风格LR", "困惑度零样本", "GLTR top-10", "LM特征LR", "RoBERTa"]
    x = np.arange(len(order))
    w = 0.26
    plt.figure(figsize=(8.6, 4.2))

    # Normalise each detector to its own HC3 scale: human mean -> 0, ChatGPT mean -> 1.
    # (needed because zero-shot scores are -mean NLL, not probabilities)
    def norm(k, v):
        h, c = s[k]["hc3_human_mean"], s[k]["hc3_chatgpt_mean"]
        return (v - h) / (c - h)

    h = [norm(k, s[k]["hc3_human_mean"]) for k in order]
    c = [norm(k, s[k]["hc3_chatgpt_mean"]) for k in order]
    q = [norm(k, s[k]["synth_mean"]) for k in order]
    plt.bar(x - w, h, w, label="HC3 人类", color="#8c8c8c")
    plt.bar(x, c, w, label="HC3 ChatGPT(2022)", color="#3b6ea5")
    plt.bar(x + w, q, w, label="Qwen2.5-0.5B(新模型)", color="#e08b3a")
    for i in range(len(order)):
        raw, det = s[order[i]]["synth_mean"], s[order[i]]["synth_detection_rate"] * 100
        plt.text(x[i] + w, q[i] + 0.03, f"均值 {raw:.2f}\n检出 {det:.0f}%", ha="center", va="bottom", fontsize=7.2, color="#a35b14")
    plt.axhline(0, color="#555", lw=0.8)
    plt.axhline(1, color="#3b6ea5", lw=0.8, ls=":")
    plt.xticks(x, names, fontsize=9)
    plt.ylim(-0.12, 1.62)
    plt.ylabel("检测器分数（各检测器归一化：人类=0，ChatGPT=1）")
    plt.title("图7 跨模型泛化：检测器对新一代模型文本是否仍然敏感")
    plt.legend(fontsize=8, loc="upper center", ncol=3, framealpha=0.92)
    plt.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES / "fig7_cross_model.png")
    plt.close()


def fig_adjudication_flow():
    fig, ax = plt.subplots(figsize=(11.2, 6.6))
    ax.set_xlim(0, 112)
    ax.set_ylim(0, 66)
    ax.axis("off")

    def box(x, y, w, h, text, fc="#eef3fb", ec="#3b6ea5", fs=8.6, tc="#1c2434", bold=False):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=1.2)
        ax.add_patch(p)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, color=tc, fontweight="bold" if bold else "normal", linespacing=1.35)

    def arrow(x1, y1, x2, y2, color="#55627a"):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11, lw=1.2, color=color, shrinkA=1, shrinkB=1))

    ax.text(56, 63.5, "图8 多源证据融合的 AI 写作研判流程（教师端）", ha="center", fontsize=12.5, fontweight="bold")

    # evidence layer
    box(2, 47, 20, 10, "① 文本检测信号\n风格特征 / 似然·GLTR / 神经分类\n（校准到 5% 人类误报率）", fc="#eef3fb")
    box(24, 47, 20, 10, "② 水印 / 溯源\nz>4 才具信息量\n无 watermark=零信息", fc="#eef3fb")
    box(46, 47, 20, 10, "③ 过程证据\n草稿·版本时间线\n粘贴/导出记录", fc="#eaf6ee", ec="#4c9a6b")
    box(68, 47, 20, 10, "④ 学生陈述\n能否解释/复现\n是否前后矛盾", fc="#eaf6ee", ec="#4c9a6b")
    box(90, 47, 20, 10, "⑤ 背景情境\n作业类型·二语学习者\n既往文风·AI 规则", fc="#eaf6ee", ec="#4c9a6b")

    box(22, 35, 68, 7.5, "证据汇总与质量核查：来源合法性 / 时间戳 / 是否经学生知情同意 / 记录反证（减轻因素）\n硬规则：三族检测器合计封顶 24 分；仅检测信号最多进入“黄色·教学沟通”", fc="#fff7e6", ec="#d99a2b", fs=8.4)
    for x in (12, 34, 56, 78, 100):
        arrow(x, 47, 56, 42.8)

    # tiers
    box(2, 20, 24, 9, "绿色 · 常规反馈\n常规批改，不提及检测分数", fc="#e8f7ee", ec="#15803d")
    box(29, 20, 24, 9, "黄色 · 教学沟通\n非对抗沟通、请学生说明思路/草稿\n不作诚信记录", fc="#fdf3d8", ec="#a16207")
    box(56, 20, 25, 9, "橙色 · 综合研判\n≥2 名教师复核：过程材料+答辩\n+现场复现写作，暂缓成绩", fc="#ffeadb", ec="#c2410c")
    box(84, 20, 26, 9, "红色 · 正式人工程序\n有具体非检测事实+多源证据\n人工委员会审查，保障申辩权", fc="#fde4e4", ec="#b91c1c")
    arrow(30, 35, 14, 29.3)
    arrow(44, 35, 41, 29.3)
    arrow(66, 35, 68.5, 29.3)
    arrow(86, 35, 96, 29.3)

    box(2, 4, 108, 10,
        "人工复核与救济：听取学生申辩 → 允许补充证据（提纲/检索记录/草稿） → 按“优势证据”标准书面说明结论与理由 → 告知申诉渠道\n"
        "反馈闭环：将误报/漏报案例回流校准阈值；把检测分仅作为“是否需要多看一眼”的触发器，而不是“有罪推定”的按钮。\n"
        "红线：任何层级都不得以检测器分数或单一证据直接认定作弊；最终结论只能由人工作出。",
        fc="#f7f9fc", ec="#8c8c8c", fs=8.2)
    for x in (14, 41, 68.5, 97):
        arrow(x, 20, x, 14.8)
    plt.savefig(FIGURES / "fig8_adjudication_flow.png")
    plt.close()


def main():
    FIGURES.mkdir(exist_ok=True)
    fig_detector_bars()
    fig_stylo_importance()
    if (RESULTS / "evasion_scores.csv").exists():
        fig_evasion()
        fig_evasion_distribution()
    if (RESULTS / "watermark_summary.json").exists():
        fig_watermark()
    if (RESULTS / "synth_summary.json").exists():
        fig_cross_model()
    fig_adjudication_flow()
    print("figures written to", FIGURES)


if __name__ == "__main__":
    main()
