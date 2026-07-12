#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/home/moondra/anaconda3/envs/drones/bin/python}"

# Meta-adaptation training defaults.
META_EPISODES="${META_EPISODES:-180}"
META_EPISODE_LENGTH="${META_EPISODE_LENGTH:-100}"
META_EPOCHS="${META_EPOCHS:-60}"
META_BATCH_SIZE="${META_BATCH_SIZE:-16}"
META_FAILURE_STEP="${META_FAILURE_STEP:-50}"

# MAPPO training defaults.
MAPPO_TIMESTEPS="${MAPPO_TIMESTEPS:-50000}"

# Evaluation defaults.
EVAL_EPISODES="${EVAL_EPISODES:-10}"
DEVICE="${DEVICE:-cpu}"

cd "$ROOT_DIR"

echo "[1/4] Training meta-adaptation model"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/mist_pipeline.py \
  --num-episodes "$META_EPISODES" \
  --episode-length "$META_EPISODE_LENGTH" \
  --num-epochs "$META_EPOCHS" \
  --batch-size "$META_BATCH_SIZE" \
  --failure-injection-step "$META_FAILURE_STEP" \
  --device "$DEVICE"

echo "[2/4] Training MAPPO baseline"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/train_payload_marl.py \
  --algo mappo \
  --total-timesteps "$MAPPO_TIMESTEPS" \
  --episode-length "$META_EPISODE_LENGTH" \
  --failure-step "$META_FAILURE_STEP" \
  --device "$DEVICE" \
  --output-dir results/marl \
  --run-name report_mappo

echo "[3/4] Running averaged comparison"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/compare_meta_vs_mappo.py \
  --mappo-timesteps "$MAPPO_TIMESTEPS" \
  --episode-length "$META_EPISODE_LENGTH" \
  --failure-step "$META_FAILURE_STEP" \
  --eval-episodes "$EVAL_EPISODES" \
  --device "$DEVICE" \
  --meta-checkpoint checkpoints/mist_encoder_d2.pt \
  --output-json results/mappo_vs_meta_comparison.json

echo "[4/4] Generating summary tables"
"$PYTHON_BIN" gym-pybullet-drones/gym_pybullet_drones/examples/generate_comparison_report.py \
  --comparison-json results/mappo_vs_meta_comparison.json \
  --output-dir results/report_compare

echo
echo "Finished."
echo "Meta results: results/mist_results.json"
echo "MAPPO run: results/marl/report_mappo/"
echo "Comparison JSON: results/mappo_vs_meta_comparison.json"
echo "Comparison CSV: results/report_compare/comparison_report.csv"
