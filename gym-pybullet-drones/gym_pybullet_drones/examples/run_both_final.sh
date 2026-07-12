#!/bin/bash
# RUN BOTH BASELINE AND MIST - Simple version with conda environment

set -e

eval "$(conda shell.bash hook)"
conda activate drones

cd "$(dirname "$0")"

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
mkdir -p overnight_results

echo ""
echo "================================================================================"
echo "  BASELINE + MIST TRAINING"
echo "================================================================================"
echo ""
echo "Configuration:"
echo "  Episodes: 100"
echo "  Epochs: 100"
echo "  Started: $TIMESTAMP"
echo ""

# Phase 1: Baseline
echo "================================================================================"
echo "  PHASE 1: BASELINE TRAINING (4-6 hours)"
echo "================================================================================"
echo ""

python3 baseline_training.py \
  --num-episodes 1000 \
  --num-epochs 100 \
  --device cpu

echo ""
echo "✓ Baseline training complete"
echo ""

# Phase 2: MIST
echo "================================================================================"
echo "  PHASE 2: MIST TRAINING (4-6 hours)"
echo "================================================================================"
echo ""

python3 mist_pipeline.py \
  --num-episodes 1000 \
  --num-epochs 100 \
  --device cpu

echo ""
echo "================================================================================"
echo "  TRAINING COMPLETE"
echo "================================================================================"
echo "Finished: $(date +"%Y-%m-%d_%H-%M-%S")"
echo ""
echo "Results saved to:"
echo "  - Baseline: baseline_checkpoints/"
echo "  - MIST: checkpoints/, results/"
echo ""
echo "To compare results:"
echo "  python3 analyze_results.py baseline_checkpoints/ results/"
echo ""
