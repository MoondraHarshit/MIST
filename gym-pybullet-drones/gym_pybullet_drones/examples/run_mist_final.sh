#!/bin/bash
# MIST LAUNCHER - Automatically sets up conda environment

eval "$(conda shell.bash hook)"
conda activate drones

cd "$(dirname "$0")"

python3 mist_pipeline.py \
  --num-episodes 1000 \
  --num-epochs 100 \
  --device cpu
