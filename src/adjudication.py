"""Multi-source evidence adjudication ("多模态研判") for suspected AI ghost-writing.

Core principle: detector output is NEVER sufficient to establish misconduct. The function below
fuses several evidence streams of different natures:

  1. text detection signals   (3 independent families: stylometric, likelihood, neural)
  2. watermark / provenance    (cryptographic signal, only informative when present & z>4)
  3. process evidence          (draft history, version timeline, paste events)
  4. student interview/defense (can the student explain and reproduce the work?)
  5. context                   (assessment type, declared AI use, prior writing baseline)

It returns a triage tier + itemised evidence + recommended actions for a HUMAN decision maker.
The tier is a workflow routing label, not a verdict of cheating.
"""
from __future__ import annotations

from dataclasses import dataclass, field

DETECTOR_FAMILIES = ("stylometric", "likelihood", "neural")

TIER_ORDER = ["GREEN", "YELLOW", "ORANGE", "RED"]
TIER_CN = {
    "GREEN": "绿色 · 常规反馈",
    "YELLOW": "黄色 · 教学沟通",
    "ORANGE": "橙色 · 综合研判",
    "RED": "红色 · 正式人工复核程序",
}


@dataclass
class Evidence:
    source: str
    item: str
    detail: str
    points: float
    direction: str = "risk"  # "risk" | "mitigating" | "neutral"
    suffices_alone: bool = False


@dataclass
class TriageResult:
    tier: str
    score: float
    evidence: list[Evidence] = field(default_factory=list)
    actions: list[str] = field(default_factory=list)
    safeguards: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    verdict: str = "not_a_verdict"

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "tier_cn": TIER_CN[self.tier],
            "risk_score": round(self.score, 1),
            "verdict": self.verdict,
            "evidence": [e.__dict__ for e in self.evidence],
            "actions": self.actions,
            "safeguards": self.safeguards,
            "notes": self.notes,
        }


def triage(
    detector_scores: dict[str, float] | None = None,
    detector_thresholds: dict[str, float] | None = None,
    watermark: dict | None = None,
    process: dict | None = None,
    interview: dict | None = None,
    context: dict | None = None,
) -> TriageResult:
    """Fuse evidence streams into a triage tier.

    Parameters
    ----------
    detector_scores / detector_thresholds : dict
        Keys in {"stylometric", "likelihood", "neural"} (or the same names used in
        `thresholds()`). A family is "flagged" when score > threshold.
    watermark : {"applicable": bool, "z": float, "threshold": 4.0, "enforced": bool}
        Only meaningful if the platform / model actually embedded a watermark.
    process : {"draft_history": bool|None, "timeline_consistent": bool|None,
               "paste_or_export_evidence": bool|None, "declared_ai_use": "none"|"assisted"|"generated"|None,
               "ai_use_allowed": bool|None}
    interview : {"explains_content": bool|None, "reproduces_key_points": bool|None, "inconsistent_claims": bool|None}
    context : {"assessment_type": "high_stakes"|"formative"|..., "prior_style_match": bool|None, "language_learner": bool|None}
    """
    det_scores = detector_scores or {}
    det_thr = detector_thresholds or {}
    process = process or {}
    interview = interview or {}
    context = context or {}
    res = TriageResult(tier="GREEN", score=0.0)

    # ---------------- 1) text detector evidence (capped, never sufficient alone) --------------
    flagged_families = []
    for fam in DETECTOR_FAMILIES:
        s = det_scores.get(fam)
        t = det_thr.get(fam)
        if s is None or t is None:
            continue
        if s > t:
            flagged_families.append(fam)
            res.evidence.append(Evidence("文本检测", f"{fam} 超过校准阈值", f"score={s:.3f} > thr={t:.3f}（旗标仅在 5% 人类误报率下校准）", 8.0, "risk"))
        else:
            res.evidence.append(Evidence("文本检测", f"{fam} 未超过阈值", f"score={s:.3f} ≤ thr={t:.3f}", 0.0, "neutral"))
    detector_points = min(24.0, 8.0 * len(flagged_families))
    if detector_points < 8.0 * len(flagged_families):
        res.notes.append("检测器证据已封顶（24 分）：无论多少检测器报警，单独都不足以超过“教学沟通”层级。")
    if len(flagged_families) >= 2:
        res.notes.append("注意：本实验显示检测器家族高度相关（都捕捉“可预测性/规整度”），多个报警不等于多个独立证据源。")

    # ---------------- 2) watermark / provenance ----------------
    watermark_points = 0.0
    wm_flagged = False
    if watermark:
        if watermark.get("applicable") and watermark.get("z") is not None:
            z = float(watermark["z"])
            z_thr = float(watermark.get("threshold", 4.0))
            if z > z_thr:
                wm_flagged = True
                watermark_points = 22.0 if watermark.get("enforced") else 12.0
                res.evidence.append(Evidence("水印/溯源", "水印 z 分数超过阈值", f"z={z:.2f} > {z_thr}（仅说明文本来自启用水印的生成系统，不直接说明谁提交、是否违规）", watermark_points, "risk"))
            else:
                hint = "；z∈(3,4] 属弱信号：不计分，仅提示教师留意输出长度与阈值设置" if z > 3.0 else ""
                res.evidence.append(Evidence("水印/溯源", "未检出水印", f"z={z:.2f} ≤ {z_thr}；未嵌入或已被改写均可能，零信息量{hint}", 0.0, "neutral"))
        else:
            res.evidence.append(Evidence("水印/溯源", "不适用", "该模型/平台未启用水印，不能以“无水印”作为反证", 0.0, "neutral"))

    # ---------------- 3) process evidence ----------------
    process_points = 0.0
    if process:
        dh = process.get("draft_history")
        if dh is False:
            process_points += 5.0
            res.evidence.append(Evidence("过程证据", "无草稿/版本记录", "缺少过程材料本身很常见（手写、离线写作），只作弱信号", 5.0, "risk"))
        elif dh is True:
            res.evidence.append(Evidence("过程证据", "有草稿/版本记录", "可进一步核对版本演进是否与最终文本一致", 0.0, "neutral"))
        tc = process.get("timeline_consistent")
        if tc is False:
            process_points += 10.0
            res.evidence.append(Evidence("过程证据", "版本时间线与提交内容不一致", "例如最终稿在极短时间内整体出现，或与历史版本风格突变", 10.0, "risk"))
        elif tc is True:
            process_points -= 6.0
            res.evidence.append(Evidence("过程证据", "版本时间线一致", "渐进式修改记录与成稿过程吻合", -6.0, "mitigating"))
        pe = process.get("paste_or_export_evidence")
        if pe is True:
            process_points += 26.0
            res.evidence.append(Evidence("过程证据", "存在整段粘贴/外部生成导出痕迹", "如编辑记录显示整段一次性粘贴自外部工具（仍需核对是否为合法引用/允许的辅助）", 26.0, "risk"))
        declared = process.get("declared_ai_use")
        allowed = process.get("ai_use_allowed")
        if declared in ("assisted", "generated"):
            if allowed is False:
                process_points += 10.0
                res.evidence.append(Evidence("过程证据", "学生已声明使用 AI，但作业不允许", f"declared={declared}；这属于“未遵守任务规则”，与“隐瞒代写”性质不同，按课程规则处理", 10.0, "risk"))
            else:
                process_points -= 8.0
                res.evidence.append(Evidence("过程证据", "已如实声明 AI 使用", f"declared={declared}；透明声明应作为减轻情节", -8.0, "mitigating"))
        elif declared == "none" and wm_flagged:
            process_points += 8.0
            res.evidence.append(Evidence("过程证据", "声明未使用 AI，但检出生成系统水印", "声明与溯源证据矛盾，需当面核实", 8.0, "risk"))

    # ---------------- 4) interview / defense ----------------
    interview_points = 0.0
    if interview:
        ec = interview.get("explains_content")
        rk = interview.get("reproduces_key_points")
        ic = interview.get("inconsistent_claims")
        if ec is False or rk is False:
            interview_points += 12.0
            res.evidence.append(Evidence("学生陈述", "无法解释核心内容/无法复述要点", "面谈或口试中不能说明论证思路、数据来源（需排除紧张、语言障碍等因素）", 12.0, "risk"))
        elif ec is True and rk is True:
            interview_points -= 12.0
            res.evidence.append(Evidence("学生陈述", "能清晰解释并复现要点", "能说明写作思路、修改原因与细节，构成实质性反证", -12.0, "mitigating"))
        if ic is True:
            interview_points += 8.0
            res.evidence.append(Evidence("学生陈述", "陈述前后矛盾", "对写作过程的关键说法不一致", 8.0, "risk"))

    # ---------------- 5) context ----------------
    context_points = 0.0
    if context:
        if context.get("prior_style_match") is False:
            context_points += 4.0
            res.evidence.append(Evidence("背景", "与本人既往写作风格差异大", "仅作参考：风格会随训练与题材变化，且检测器对正式文风误报更高", 4.0, "risk"))
        if context.get("language_learner"):
            context_points -= 4.0
            res.evidence.append(Evidence("背景", "语言学习者", "二语写作常呈现“模板化、句长均匀”等特征，误报风险更高", -4.0, "mitigating"))
        if context.get("assessment_type") == "formative":
            context_points -= 3.0
            res.evidence.append(Evidence("背景", "形成性/低风险作业", "应以教学反馈为主，不宜启动正式诚信程序", -3.0, "mitigating"))

    total = detector_points + watermark_points + process_points + interview_points + context_points
    total = float(max(0.0, min(100.0, total)))
    res.score = total

    # ---------------- tiering with explicit safeguards ----------------
    if total >= 60:
        tier = "RED"
    elif total >= 35:
        tier = "ORANGE"
    elif total >= 14:
        tier = "YELLOW"
    else:
        tier = "GREEN"

    # safeguard 1: detector evidence alone can never exceed YELLOW (<= 24 points)
    non_detector_risk = watermark_points + max(0.0, process_points) + max(0.0, interview_points) + max(0.0, context_points)
    if tier in ("ORANGE", "RED") and non_detector_risk < 10:
        tier = "YELLOW"
        res.notes.append("触发保护规则：除检测器分数外缺少独立的非检测证据，层级降为黄色（仅沟通，不作诚信认定）。")

    # safeguard 1b: a direct paste/export record is a concrete process fact -> at least ORANGE
    if process.get("paste_or_export_evidence") is True and tier in ("GREEN", "YELLOW"):
        tier = "ORANGE"
        res.notes.append("存在整段粘贴/外部导出记录：属于具体过程事实，至少进入橙色综合研判（仍需核实是否为允许的辅助或引用）。")

    # safeguard 2: RED requires at least one concrete non-detector fact AND interview/statement evidence
    if tier == "RED":
        strong_non_detector = wm_flagged or process.get("paste_or_export_evidence") is True or process.get("timeline_consistent") is False
        if not strong_non_detector:
            tier = "ORANGE"
            res.notes.append("触发保护规则：红色层级需要水印/过程证据等具体事实支撑；仅有检测与面谈印象时进入橙色综合研判。")

    res.tier = tier

    # ---------------- recommended actions ----------------
    if tier == "GREEN":
        res.actions = ["按常规作业反馈处理，不提及检测器分数。", "如学生主动询问，可说明 AI 使用边界与引用规范。"]
    elif tier == "YELLOW":
        res.actions = [
            "不指控、不记录诚信问题；以“了解写作过程”为目的进行一次非对抗性沟通。",
            "请学生口头说明文章思路、关键资料来源与修改过程，并邀请其提交草稿/笔记（若有）。",
            "结合课程 AI 使用规则给出写作建议；如需，安排一次课堂内或受控环境的小型写作以建立过程证据。",
        ]
    elif tier == "ORANGE":
        res.actions = [
            "暂缓成绩评定，转入综合研判：由至少两名教师（非仅任课教师）复核。",
            "核验过程材料（版本历史、大纲、参考文献、笔记）与口头答辩/现场复现写作。",
            "听取学生解释，记录正反两方面证据；允许学生补充证据（如写作提纲、检索记录）。",
            "结论按“证据是否达到优势证明标准”作出，并在报告中写明检测分数的不确定性。",
        ]
    else:  # RED
        res.actions = [
            "启动学校规定的正式学术诚信程序，由人工委员会审查全部证据链。",
            "向学生明示指控依据与申辩权利，给予充分申辩期；不得以检测分数作为唯一依据。",
            "核对水印/过程日志的完整性与来源合法性（隐私、数据最小化）。",
            "无论结论如何，提供补考/重写等替代性评价方案，避免“一票否决”。",
        ]

    res.safeguards = [
        "最终结论只能由人工作出；本工具输出为流程分诊建议，不是作弊认定（verdict=not_a_verdict）。",
        "检测器分数受文本长度、文体、语言水平影响，存在误报；不得单独作为处罚依据。",
        "学生享有知情、申辩与补充证据的权利；应告知使用了哪些检测手段。",
        "证据保存遵循最小必要原则，仅用于本次核查，不进入无关档案。",
        "若学生处于语言学习阶段或使用辅助技术，应对误报风险做专门评估。",
    ]
    return res


if __name__ == "__main__":
    # tiny demo
    r = triage(
        detector_scores={"stylometric": 0.93, "likelihood": 0.91, "neural": 0.97},
        detector_thresholds={"stylometric": 0.884, "likelihood": 0.43, "neural": 0.50},
    )
    print(r.to_dict()["tier"], r.score, r.notes)
