#!/usr/bin/env bash
# End-to-end reproduction of all experiments in reports/REPORT.md.
#
# Tested on: Windows 11 (Git Bash), Python 3.13, 20 logical CPU cores, no GPU.
# Total wall time on the reference machine: roughly 1.5 - 2.5 hours (CPU only);
# RoBERTa scoring, GPT-2 feature extraction and Qwen text generation dominate.
#
# Usage:
#   bash scripts/run_all.sh            # full pipeline
#   bash scripts/run_all.sh detectors  # only stage 1 (baseline detection, ~40 min)
# Stages: data | detectors | evasion | watermark | synth | figures | check
set -uo pipefail
cd "$(dirname "$0")/.."

PY="${PYTHON:-python}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
STAGES="${1:-all}"
want() { [ "$STAGES" = "all" ] || [ "$STAGES" = "$1" ]; }

# ---------------------------------------------------------------- 0. data + weights
if want data; then
  echo "== [0] download corpus + model weights, build dataset splits"
  "$PY" scripts/download_data.py
  "$PY" scripts/download_models.py
  "$PY" -m src.data
fi

# ---------------------------------------------------------------- 1. detectors (D1-D4)
if want detectors; then
  echo "== [1] detectors"
  "$PY" -m src.detectors.stylometric            # D1 style LR + GBDT upper bound
  "$PY" -m src.detectors.perplexity --workers 7 # LM features -> D2 zero-shot, D2' GLTR, D3 LM-feature LR
  "$PY" -m src.detectors.neural                 # D4 HC3 RoBERTa
  "$PY" -m src.experiments.exp1_detection       # tables + fig1_roc.png + fig2/fig3 data
fi

# ---------------------------------------------------------------- 2. evasion + adaptive attack
if want evasion; then
  echo "== [2] evasion experiment (M0-M3), adaptive attack (M4), then scoring"
  "$PY" -m src.experiments.exp2_evasion generate --n 50 --para 30 --workers 4 --threads 4
  "$PY" -m src.experiments.exp4_adaptive --rounds 2 --workers 7   # must run before scoring (adds M4 rows)
  "$PY" -m src.experiments.exp2_evasion score --workers 7
  "$PY" -m src.experiments.exp2_evasion summarize
fi

# ---------------------------------------------------------------- 3. watermark
if want watermark; then
  echo "== [3] green-list watermark generation, attacks and evaluation"
  "$PY" -m src.experiments.exp3_watermark all --workers 4 --threads 4
fi

# ---------------------------------------------------------------- 4. cross-model samples
if want synth; then
  echo "== [4] Qwen2.5-0.5B-Instruct synthetic samples: cross-model detection"
  "$PY" -m src.experiments.exp_synth all --workers 4 --threads 4
fi

# ---------------------------------------------------------------- 5. figures
if want figures; then
  echo "== [5] figures (fig2 - fig8; fig1 is produced by exp1_detection)"
  "$PY" -m src.experiments.make_figures
fi

# ---------------------------------------------------------------- 6. checks
if want check || [ "$STAGES" = "all" ]; then
  echo "== [6] unit tests, demo cases and CLI examples"
  "$PY" -m unittest discover -s tests -v
  "$PY" -m src.cli triage examples/evidence_case.json || true
  "$PY" -m src.cli analyze examples/essay_ai.txt || true
  "$PY" -m src.cli rewrite examples/essay_ai.txt --strength medium -o out/revised.txt --show-edits || true
  echo "done. Results in results/, figures in figures/, report in reports/REPORT.md"
fi
