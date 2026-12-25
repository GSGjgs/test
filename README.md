# 面向 AI 写作场景“去 AI 味”：文本 AI 检测、去 AI 特征攻防研究

> 课程作业 2 · 完整开源仓库  
> 主报告：[`reports/REPORT.md`](reports/REPORT.md)　·　研判原型：[`demo/adjudication_demo.html`](demo/adjudication_demo.html)　·　许可：MIT（数据 CC-BY-SA-4.0）

本仓库系统研究了中文写作场景下 **AI 文本检测** 与 **“去 AI 味”规避改写** 的攻防：实现 5 类可本地运行的检测器、1 种绿名单水印、1 套带审计日志的规则改写工具和 1 套教师端多源证据研判流程，并在 HC3-Chinese 构建的问题级划分数据集（1,302 对 / 2,604 条）和 58 条 Qwen2.5-0.5B-Instruct 新样本上完成四组对照实验。**所有模型均在本地 CPU 推理，不调用任何商业检测器 API。**

---

## 1. 交付物与评分项对照

| 评分项 / 作业要求 | 本仓库对应内容 |
|---|---|
| 基础检测实验设计与实现（30 分） | 5 类检测器：可解释风格特征 LR/GBDT（D1，60 维、6 组特征）、GPT-2 中文困惑度零样本（D2）、GLTR top-10（D2′）、LM 特征 LR（D3）、HC3 中文 RoBERTa（D4）；统一在 dev 上按 5% 人类误报率校准阈值，报告 AUC+95% CI、TPR@FPR5%/1%、Acc/P/R/F1、实际 FPR。代码 `src/detectors/`、`src/experiments/exp1_detection.py` |
| 规避方案对照测试与数据分析（30 分） | 7 种规避方法（M0 原始、M1 Prompt 去味、M1′ 中性复述对照、M2a/b/c 规则轻/中/强、M3 混合、M4 检测器引导自适应）+ 水印攻击实验（规则改写 / Prompt 改写 / 10%–50% 随机替换）；记录检出率、集成规避率、语义相似度、z 值等逐样本数据。代码 `src/experiments/exp2_evasion.py`、`exp3_watermark.py`、`exp4_adaptive.py` |
| “去 AI 味”辅助工具 | `src/humanizer.py` + `src/cli.py`（`analyze` / `rewrite` / `score` / `triage`），四通道规则改写、强度可调、强制编辑日志 `.editlog.json` 与透明声明；说明见 [`docs/tool_design.md`](docs/tool_design.md) |
| 多模态研判流程设计（20 分） | 五类异质证据（3 族检测 / 水印 / 过程 / 陈述 / 情境）融合，四层级 + 三条硬性护栏（检测封顶 24 分、非检测证据门槛、红色具体事实门槛），仅检测信号最多进入“黄色·教学沟通”，永不自动认定作弊。代码 `src/adjudication.py`、说明 [`docs/adjudication_workflow.md`](docs/adjudication_workflow.md)、流程图 `figures/fig8_adjudication_flow.png`、交互原型 `demo/adjudication_demo.html` |
| 风险、伦理与边界分析（20 分） | 报告第 11 节 + 详版 [`docs/ethics_and_boundaries.md`](docs/ethics_and_boundaries.md)：学生/教师/机构风险表、技术边界 6 条、五项伦理原则、机构政策清单、中国法域合规提示 |
| 拓展（最多 +10 分） | 跨模型检测（Qwen vs ChatGPT，特征漂移分析）、检测器引导的自适应攻击（1,100 候选、2 轮搜索）、可解释性（特征组贡献）、交互式研判原型、可复现脚本 `scripts/run_all.sh` |
| 实验脚本、对照数据、图表、参考文献 | `src/`、`scripts/`、`results/`、`figures/`（8 张图）、`docs/references.md`（39 条）与报告第 13 节 |

---

## 2. 核心结果速览

**实验一 · 基础检测（HC3 测试集 600 条，阈值均按 dev 人类 5% FPR 校准）**

| 检测器 | AUC [95% CI] | TPR@FPR5% | TPR@FPR1% | 主要短板 |
|---|---|---|---|---|
| D1 风格特征 LR | 0.959 [0.943, 0.973] | 79.3% | 44.7% | 百科体人类 FPR 7.2%；跨模型检出仅 19% |
| D2 困惑度零样本 | 0.945 [0.922, 0.964] | 84.7% | 48.7% | 长文本 FPR 14.3%；finance/nlpcc FPR 37%–40% |
| D2′ GLTR Top-10 | 0.948 [0.926, 0.966] | 84.0% | 54.0% | 长文本 FPR 15.7% |
| D3 LM 特征 LR | 0.985 [0.975, 0.993] | 94.3% | 83.3% | 短文本 FPR 16.4% |
| D4 有监督 RoBERTa | 1.000 [1.000, 1.000] | 100% | 100% | 百科体人类 FPR **10.8%**；黑箱不可解释 |
| D1′ 风格 GBDT | 0.973 [0.962, 0.982] | 82.7% | 69.3% | 同 D1 |

**实验二 · “去 AI 味”规避对照（n=50；检出率 / 三族集成规避率）**

| 方法 | D1 风格LR | D3 LM特征LR | D4 RoBERTa | 集成规避率 | 语义相似度 |
|---|---|---|---|---|---|
| M0 原始 AI | 74% | 94% | 100% | 0% | 1.00 |
| M1 Prompt 去味（Qwen 0.5B） | 64% | 96% | 100% | 0% | 0.81 |
| M2b 规则·中 | 48% | 94% | 100% | 2% | 0.97 |
| M2c 规则·强 | 28% | 78% | 96% | 14% | 0.94 |
| **M4 自适应攻击** | **10%** | **58%** | **80%** | **26%** | 0.92 |

结论：小模型 Prompt“去 AI 味”对整体规避**无效**；规则改写主要打穿风格检测器；自适应攻击可把集成平均概率从 0.941 压到 0.476，但制造明显病句（见报告 5.3 节 E013 例），且 RoBERTa 仍检出 80%。

**实验三 · 绿名单水印（γ=0.25, δ=2.0, seed=20240601, 20 条水印 + 20 条对照）**

- 干净水印文本平均 z=5.60，z>4 检出 80%、z>3 为 100%，AUROC（水印 vs 未加水印）=1.000；640 条不含水印文本（20 条同 prompt 生成 + 600 条真实 HC3）z>4 **零误报**。
- 规则改写几乎不伤水印（强模式 z 保留 0.80，z>4 仍检出 55%）；Prompt 改写降至 25%；随机替换 10% 字符即降至 25%、50% 时平均 z=0.47、检出 0%。衰减比理论 z(1−p) 更陡（上下文依赖 + BPE 重分词导致 token 数增加 53%）。
- 结论：水印是“存在即证据、缺失不证明”的来源信号，不能反推“没用 AI”。

**拓展 · 跨模型与自适应攻击**

- Qwen2.5-0.5B 新样本（58 条）：风格 LR 检出仅 **19.0%**（AUC 0.724，特征漂移：Qwen 不用 AI 高频词但 54% 句子带列表标记）；困惑度 98.3%、GLTR 94.8%、LM 特征 LR 87.9%、RoBERTa 100%（AUC 0.9995）。
- M4 自适应：2 轮、1,100 候选；最优配置集中于 medium 强度不同随机种子；三族全低于阈值 9/50，RoBERTa 仍对 35/50 给出 >0.9 概率。

**工具与研判**

- `python -m src.cli analyze / rewrite / score / triage` 四个子命令，16 项单元测试全部通过。
- 七种情景（`results/adjudication_cases.json`）：A=29 黄色、B=59 橙色、C=100 红色、D=6 绿色、E=25 黄色、F=36 橙色、G=36 橙色；仅检测信号（情景 A）永远到不了橙色。

---

## 3. 仓库结构

```
├─ README.md
├─ reports/REPORT.md                主报告（摘要、交付物、4 组实验、工具、研判流程、缺陷谱系、伦理、结论、参考文献、附录）
├─ docs/
│  ├─ detector_survey.md            开源检测器调研（4 大方法族、代表工作、弱点、中文场景特殊性）
│  ├─ tool_design.md                辅助工具设计说明（目标/反目标、架构、改写通道、日志、边界）
│  ├─ adjudication_workflow.md      多源证据研判流程（证据权重、护栏、步骤、情景）
│  ├─ ethics_and_boundaries.md      风险、伦理与技术边界（详版）
│  └─ references.md                 39 条参考文献
├─ demo/adjudication_demo.html      研判流程交互原型（纯前端、离线可用）
├─ src/
│  ├─ common.py data.py features.py lm.py metrics.py humanizer.py adjudication.py cli.py
│  ├─ detectors/   stylometric.py perplexity.py neural.py watermark.py score_all.py
│  └─ experiments/ exp1_detection.py exp2_evasion.py exp3_watermark.py exp4_adaptive.py exp_synth.py make_figures.py
├─ scripts/         download_data.py  download_models.py  run_all.sh
├─ tests/           test_humanizer.py test_adjudication.py test_watermark.py   （16 项）
├─ examples/        essay_ai.txt  evidence_case.json
├─ data/processed/  dataset_{train,dev,test}.jsonl  pairs_*.jsonl  all_texts.jsonl  data_stats.json
├─ results/         检测器指标/预测、规避与自适应结果、水印结果、跨模型结果、研判情景
├─ figures/         fig1_roc.png … fig8_adjudication_flow.png
├─ requirements.txt  LICENSE  .gitignore
```

`data/raw/`、`models/`、`results/models/*.joblib`、`out/` 已加入 `.gitignore`，由脚本重新生成/下载。

---

## 4. 环境与安装

- Python 3.13（在 Windows 11 + Git Bash 上测试；Linux/macOS 同理），**CPU 即可**，参考机器 20 逻辑核、无 GPU。PyTorch 2.16 CPU、Transformers 5.27。
- 安装依赖：

```bash
python -m pip install -r requirements.txt
```

- 下载语料与权重（默认走 hf-mirror；可用 `HF_ENDPOINT` 覆盖）：

```bash
python scripts/download_data.py     # HC3-Chinese -> data/raw/hc3_zh_all.jsonl (~21 MB)
python scripts/download_models.py   # gpt2-chinese (400 MB)、qwen2.5-0.5b-instruct (~1 GB)、chatgpt-detector-roberta-chinese (410 MB)
```

模型清单：`uer/gpt2-chinese-cluecorpussmall`、`Qwen/Qwen2.5-0.5B-Instruct`、`Hello-SimpleAI/chatgpt-detector-roberta-chinese`；数据：`Hello-SimpleAI/HC3-Chinese`（CC-BY-SA-4.0）。

---

## 5. 一键复现

```bash
bash scripts/run_all.sh              # 全流程（CPU 约 1.5–2.5 小时）
bash scripts/run_all.sh detectors    # 仅基础检测（数据 + D1–D4 + 实验一，约 40–50 分钟）
bash scripts/run_all.sh evasion      # 仅规避与自适应（M0–M4）
bash scripts/run_all.sh watermark    # 仅水印（约 6 分钟）
bash scripts/run_all.sh synth        # 仅跨模型样本
bash scripts/run_all.sh figures      # 仅重绘 fig2–fig8
bash scripts/run_all.sh check        # 单元测试 + CLI 示例
```

也可以按附录 A.2（`reports/REPORT.md`）逐条运行。阶段与产物对应：

| 阶段 | 命令 | 产物 | 参考耗时 |
|---|---|---|---|
| 数据 | `python -m src.data` | `data/processed/*` | <1 分钟 |
| D1 | `python -m src.detectors.stylometric` | `stylometric_metrics.json`、`models/stylometric.joblib` | ~1 分钟 |
| D2/D2′/D3 | `python -m src.detectors.perplexity --workers 7` | `lm_features.jsonl`、`perplexity_metrics.json`、`models/lm_feature_lr.joblib` | ~30 分钟 |
| D4 | `python -m src.detectors.neural` | `neural_metrics.json` | ~10 分钟 |
| 实验一 | `python -m src.experiments.exp1_detection` | `exp1_summary.json`、`test_all_scores.csv`、`figures/fig1_roc.png` | ~1 分钟 |
| 实验二 | `generate` → `exp4_adaptive` → `score` → `summarize`（见 `run_all.sh`） | `evasion_variants.jsonl`、`adaptive_variants.jsonl`、`evasion_scores.csv`、`evasion_summary.json` | ~25 分钟 |
| 实验三 | `python -m src.experiments.exp3_watermark all --workers 4 --threads 4` | `watermark_generations.jsonl`、`watermark_attacks.jsonl`、`watermark_summary.json` | ~6 分钟 |
| 跨模型 | `python -m src.experiments.exp_synth all --workers 4 --threads 4` | `synth_qwen*.jsonl/csv`、`synth_summary.json` | ~5 分钟 |
| 图表 | `python -m src.experiments.make_figures` | `figures/fig2–fig8` | ~15 秒 |
| 测试 | `python -m unittest discover -s tests -v` | 16 项通过 | <1 秒 |
| 情景 | `python -m src.cli triage examples/evidence_case.json` | 研判输出 JSON | <1 秒 |

> 注意：`exp2_evasion score` 必须在 `exp4_adaptive` **之后**运行，因为打分函数会把 `adaptive_variants.jsonl` 并入变体表（`evasion_scores.csv` = 50×7 + 30 行）。

---

## 6. “去 AI 味”辅助工具用法

```bash
# 1) 诊断文本的“AI 味”模式
python -m src.cli analyze examples/essay_ai.txt

# 2) 改写（light / medium / strong），写出改写稿与强制编辑日志 .editlog.json
python -m src.cli rewrite examples/essay_ai.txt --strength medium -o out/revised.txt --show-edits

# 3) 用 5 个检测器给文本打分，并演示“仅检测信号”的分诊结果（最多黄色）
python -m src.cli score out/revised.txt

# 4) 多源证据研判（JSON 输入：检测分数、阈值、水印、过程证据、面谈、情境）
python -m src.cli triage examples/evidence_case.json
```

- 工具**纯本地运行、不上传文本**；每次改写都写出 `.editlog.json`（强度、种子、逐条编辑、前后诊断、透明声明），支持“透明使用 AI 辅助”的课程规范。
- 设计定位是**写作反馈与风格学习**，不提供绕过商业检测器的功能；技术边界见 [`docs/tool_design.md`](docs/tool_design.md) 与报告第 8、11 节。
- 研判流程交互原型：浏览器直接打开 `demo/adjudication_demo.html`（预设 A–E，任意调整滑块与开关即可看到证据表与层级变化；与 Python `triage()` 规则一致）。

---

## 7. 图表清单

| 图 | 文件 | 内容 |
|---|---|---|
| 图 1 | `figures/fig1_roc.png` | 六种检测器 ROC 曲线（HC3 测试集 n=600） |
| 图 2 | `figures/fig2_detector_bars.png` | 六种检测器 AUC / TPR@5% / TPR@1% 对比 |
| 图 3 | `figures/fig3_stylo_importance.png` | 风格 LR 的 Top-14 标准化系数与特征组贡献 |
| 图 4 | `figures/fig4_evasion.png` | 各规避手段下检出率 + 规避收益 vs 语义代价 |
| 图 5 | `figures/fig5_evasion_distribution.png` | 各改写策略的三族平均 AI 概率箱线图 |
| 图 6 | `figures/fig6_watermark.png` | 水印 z 分布 + 各类攻击后的 z 残留（含理论线 z(1−p)） |
| 图 7 | `figures/fig7_cross_model.png` | 跨模型泛化（归一化到 人类=0、ChatGPT=1） |
| 图 8 | `figures/fig8_adjudication_flow.png` | 多源证据研判流程图 |

---

## 8. 局限与使用声明

- 数据为 HC3-Chinese（ChatGPT 2022；人类回答偏网络问答/百科体、平均约 230 字），生成模型为本地 Qwen2.5-0.5B-Instruct；结论向真实课堂、前沿大模型的外推需谨慎。
- 未评测任何商业检测器；阈值只在本文 dev 上校准；语义度量使用字符 n-gram 等自动指标，未做大规模人工评分。
- 本项目是**防御性对抗评估**：公开代码与数据是为了让检测器的误报、漏报与可绕过性可复现、可审计。**任何检测分数、水印缺失或不显著，都不能作为认定学生作弊的依据**；研判流程的所有层级都不是作弊认定，最终结论只能由人工作出（见报告第 9、11 节）。

## 9. 许可与引用

- 代码：MIT（见 `LICENSE`）。第三方数据（Hello-SimpleAI/HC3-Chinese 为 CC-BY-SA-4.0）与模型权重遵循各自许可，未在本仓库重新分发。
- 如引用本工作，可使用 `CITATION.cff` 中的条目。
