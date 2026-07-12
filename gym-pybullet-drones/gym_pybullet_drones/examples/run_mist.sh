#!/bin/bash
# SIMPLE MIST TRAINING SCRIPT
# Just run MIST training - no frills

echo "Starting MIST Training..."
echo "Episodes: 100"
echo "Epochs: 100"
echo ""

python3 mist_pipeline.py \
  --num-episodes 100 \
  --num-epochs 100 \
  --device cpu
