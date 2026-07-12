#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/moondra/anaconda3/envs/drones/bin/python}"

META_EPISODES="${META_EPISODES:-90}"
META_LENGTH="${META_LENGTH:-100}"
META_EPOCHS="${META_EPOCHS:-30}"
META_BATCH="${META_BATCH:-16}"
FAILURE_STEP="${FAILURE_STEP:-50}"
MAPPO_TIMESTEPS="${MAPPO_TIMESTEPS:-20000}"
EVAL_EPISODES="${EVAL_EPISODES:-5}"

cd "$ROOT_DIR"

echo "[1/4] Training meta-adaptation model"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/mist_pipeline.py \
  --num-episodes "$META_EPISODES" \
  --episode-length "$META_LENGTH" \
  --num-epochs "$META_EPOCHS" \
  --batch-size "$META_BATCH" \
  --failure-injection-step "$FAILURE_STEP" \
  --device cpu

echo "[2/4] Running MAPPO vs meta comparison"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/compare_meta_vs_mappo.py \
  --mappo-timesteps "$MAPPO_TIMESTEPS" \
  --episode-length "$META_LENGTH" \
  --failure-step "$FAILURE_STEP" \
  --eval-episodes "$EVAL_EPISODES" \
  --device cpu \
  --meta-checkpoint checkpoints/mist_encoder_d2.pt \
  --output-json results/mappo_vs_meta_comparison.json

echo "[3/4] Generating report tables"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/generate_comparison_report.py \
  --comparison-json results/mappo_vs_meta_comparison.json \
  --output-dir results/report_compare

echo "[4/4] Done"
echo "Markdown report: results/report_compare/comparison_report.md"
echo "CSV report: results/report_compare/comparison_report.csv"
