#!/bin/bash
# VERIFY SUBMISSION PACKAGE
# 
# Run this script to confirm all files are present before overnight training
# Usage: bash verify_submission.sh

echo ""
echo "================================================================================"
echo "  SUBMISSION PACKAGE VERIFICATION"
echo "================================================================================"
echo ""

EXAMPLES_DIR="gym-pybullet-drones/gym_pybullet_drones/examples"

if [ ! -d "$EXAMPLES_DIR" ]; then
    echo "Error: Cannot find $EXAMPLES_DIR"
    echo "Please run this script from the MAAC directory"
    exit 1
fi

echo "Checking files in: $EXAMPLES_DIR"
echo ""

# Array of required files
declare -a REQUIRED_FILES=(
    "overnight_training.py"
    "train_comparison.py"
    "baseline_training.py"
    "mist_pipeline.py"
    "validate_setup.py"
    "analyze_results.py"
    "READY.py"
    "run_overnight.sh"
)

ALL_PRESENT=1

echo "Main Training Scripts:"
for file in "${REQUIRED_FILES[@]}"; do
    if [ -f "$EXAMPLES_DIR/$file" ]; then
        echo "  ✓ $file"
    else
        echo "  ✗ $file - MISSING!"
        ALL_PRESENT=0
    fi
done

echo ""
echo "Documentation Files:"
DOCS=(
    "OVERNIGHT_TRAINING_README.md"
    "../OVERNIGHT_TRAINING_README.md"
)

for doc in "${DOCS[@]}"; do
    if [ -f "$doc" ]; then
        echo "  ✓ $(basename $doc)"
        break
    fi
done

echo ""

if [ $ALL_PRESENT -eq 1 ]; then
    echo "================================================================================"
    echo "  ✓ ALL FILES PRESENT - READY TO START TRAINING"
    echo "================================================================================"
    echo ""
    echo "To start overnight training, run:"
    echo ""
    echo "  cd $EXAMPLES_DIR"
    echo "  python overnight_training.py --episodes 100 --epochs 100 --device cpu"
    echo ""
    echo "Expected duration: 8-12 hours on CPU"
    echo ""
else
    echo "================================================================================"
    echo "  ✗ SOME FILES ARE MISSING"
    echo "================================================================================"
    echo ""
    echo "Please ensure you're in the MAAC directory and all files have been created"
    echo ""
    exit 1
fi
