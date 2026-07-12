#!/bin/bash
# BASELINE LAUNCHER - Automatically sets up conda environment

eval "$(conda shell.bash hook)"
conda activate drones

cd "$(dirname "$0")"

python3 baseline_training.py \
  --num-episodes 1000 \
  --num-epochs 100 \
  --device cpu
