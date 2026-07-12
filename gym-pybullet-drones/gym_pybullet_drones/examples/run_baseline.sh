#!/bin/bash
# SIMPLE BASELINE TRAINING SCRIPT
# Just run baseline training - no frills

echo "Starting Baseline Training..."
echo "Episodes: 100"
echo "Epochs: 100"
echo ""

python3 baseline_training.py \
  --num-episodes 100 \
  --num-epochs 100 \
  --device cpu
