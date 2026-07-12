#!/usr/bin/env python3
"""
MASTER TRAINER - Direct execution, no subprocess complexity

This is the simplest possible launcher. It directly runs the training.

Usage:
  python3 master_trainer.py baseline    # Baseline only
  python3 master_trainer.py mist        # MIST only  
  python3 master_trainer.py both        # Both (default)
"""

import sys
import subprocess
from pathlib import Path

def run_baseline():
    """Run baseline training."""
    print("\n" + "="*80)
    print("  BASELINE TRAINING")
    print("="*80 + "\n")
    
    return subprocess.call([
        'python3', 'baseline_training.py',
        '--num-episodes', '100',
        '--num-epochs', '100',
        '--device', 'cpu'
    ])

def run_mist():
    """Run MIST training."""
    print("\n" + "="*80)
    print("  MIST TRAINING")
    print("="*80 + "\n")
    
    return subprocess.call([
        'python3', 'mist_pipeline.py',
        '--num-episodes', '100',
        '--num-epochs', '100',
        '--device', 'cpu'
    ])

def main():
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
    else:
        mode = 'both'
    
    Path('overnight_results').mkdir(exist_ok=True)
    
    if mode == 'baseline':
        return run_baseline()
    elif mode == 'mist':
        return run_mist()
    elif mode == 'both':
        ret1 = run_baseline()
        if ret1 != 0:
            print("\nBaseline training failed!")
            return ret1
        ret2 = run_mist()
        if ret2 != 0:
            print("\nMIST training failed!")
            return ret2
        return 0
    else:
        print(f"Unknown mode: {mode}")
        print("Usage: python3 master_trainer.py [baseline|mist|both]")
        return 1

if __name__ == '__main__':
    sys.exit(main())
