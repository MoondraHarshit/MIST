#!/bin/bash
# RUN BOTH BASELINE AND MIST - SIMPLE VERSION

set -e

echo "================================================================================"
echo "  BASELINE vs MIST TRAINING"
echo "================================================================================"
echo ""

TIMESTAMP=$(date +"%Y-%m-%d_%H-%M-%S")
LOG_DIR="overnight_results"
mkdir -p "$LOG_DIR"

echo "Configuration:"
echo "  Episodes: 100"
echo "  Epochs: 100"
echo "  Started: $TIMESTAMP"
echo "  Logs: $LOG_DIR/"
echo ""

# Run baseline
echo "================================================================================"
echo "  Phase 1: BASELINE TRAINING (4-6 hours)"
echo "================================================================================"
echo ""

BASELINE_LOG="$LOG_DIR/baseline_$TIMESTAMP.log"
echo "Logging to: $BASELINE_LOG"
echo ""

python3 baseline_training.py \
  --num-episodes 100 \
  --num-epochs 100 \
  --device cpu \
  2>&1 | tee "$BASELINE_LOG"

echo ""
echo "================================================================================"
echo "  Phase 2: MIST TRAINING (4-6 hours)"
echo "================================================================================"
echo ""

MIST_LOG="$LOG_DIR/mist_$TIMESTAMP.log"
echo "Logging to: $MIST_LOG"
echo ""

python3 mist_pipeline.py \
  --num-episodes 100 \
  --num-epochs 100 \
  --device cpu \
  2>&1 | tee "$MIST_LOG"

echo ""
echo "================================================================================"
echo "  COMPLETE"
echo "================================================================================"
echo "Finished: $(date +"%Y-%m-%d_%H-%M-%S")"
echo ""
echo "Results:"
echo "  Baseline checkpoints: baseline_checkpoints/"
echo "  MIST checkpoints: checkpoints/"
echo "  Logs: $LOG_DIR/"
echo ""
echo "To compare:"
echo "  python3 analyze_results.py baseline_checkpoints/ results/"
echo ""
