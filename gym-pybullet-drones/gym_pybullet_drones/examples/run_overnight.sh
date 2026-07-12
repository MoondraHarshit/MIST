#!/bin/bash
# OVERNIGHT TRAINING SCRIPT
# Run both baseline and MIST training for comparison
# Estimated duration: 8-12 hours on CPU
#
# Before running:
# 1. Ensure conda drones environment is activated
# 2. cd to gym-pybullet-drones/gym_pybullet_drones/examples/
# 3. Run this script

set -e

echo "================================================================================"
echo "  BASELINE vs MIST - OVERNIGHT TRAINING"
echo "================================================================================"

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
echo "Started: $TIMESTAMP"

# Configuration for proper overnight training
NUM_EPISODES=100
NUM_EPOCHS=100
DEVICE=cpu

echo ""
echo "Configuration:"
echo "  Episodes: $NUM_EPISODES"
echo "  Epochs: $NUM_EPOCHS"
echo "  Device: $DEVICE"
echo "  Expected time: 8-12 hours on CPU"
echo ""

# Create results directory
mkdir -p overnight_results

# Run comparison training
echo "Starting training pipeline..."
python train_comparison.py \
    --mode both \
    --num-episodes $NUM_EPISODES \
    --num-epochs $NUM_EPOCHS \
    --device $DEVICE

FINISH_TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")

echo ""
echo "================================================================================"
echo "  TRAINING COMPLETE"
echo "================================================================================"
echo "Finished: $FINISH_TIMESTAMP"
echo ""
echo "Results available in:"
echo "  - overnight_results/: Training logs and summaries"
echo "  - baseline_checkpoints/: Baseline model and results"
echo "  - checkpoints/: MIST model checkpoints"
echo "  - results/: MIST test results"
echo ""
echo "To analyze results:"
echo "  python analyze_results.py baseline_checkpoints/ results/"
echo ""
