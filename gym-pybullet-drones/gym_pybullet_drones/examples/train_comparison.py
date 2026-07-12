#!/usr/bin/env python3
"""
OVERNIGHT TRAINING SCRIPT - Baseline vs MIST Comparison

This script runs both baseline and MIST training for comprehensive comparison.
Designed to run unattended overnight with proper logging.

Usage:
  # Run both:
  python train_comparison.py --mode both --num-episodes 100 --num-epochs 100 --device cpu
  
  # Run baseline only:
  python train_comparison.py --mode baseline --num-episodes 100 --num-epochs 100 --device cpu
  
  # Run MIST only:
  python train_comparison.py --mode mist --num-episodes 100 --num-epochs 100 --device cpu

Configuration:
  - Baseline: 100 episodes (1100 samples) + 100 epochs training
  - MIST: 100 episodes + 100 epochs context encoder training
  - Full testing on 7 failure scenarios
  - Comprehensive logging and checkpointing
"""

import os
import sys
import subprocess
import argparse
import json
from datetime import datetime
from pathlib import Path

# Create results directory
RESULTS_DIR = Path("overnight_results")
RESULTS_DIR.mkdir(exist_ok=True)

def get_timestamp():
    """Get formatted timestamp."""
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

def run_baseline(num_episodes: int, num_epochs: int, device: str):
    """Run baseline training."""
    print("\n" + "="*80)
    print("  BASELINE TRAINING START")
    print("="*80)
    print(f"  Episodes: {num_episodes}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Device: {device}")
    print(f"  Timestamp: {get_timestamp()}")
    
    log_file = RESULTS_DIR / f"baseline_{get_timestamp()}.log"
    
    cmd = [
        "python", "baseline_training.py",
        "--num-episodes", str(num_episodes),
        "--num-epochs", str(num_epochs),
        "--device", device,
        "--save-path", f"baseline_{get_timestamp()}.pt"
    ]
    
    with open(log_file, 'w') as f:
        f.write(f"Baseline Training Log\n")
        f.write(f"Started: {get_timestamp()}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write("="*80 + "\n\n")
        f.flush()
        
        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True
        )
    
    print(f"\n✓ Baseline training complete (exit code: {result.returncode})")
    print(f"  Log: {log_file}")
    
    return result.returncode == 0, log_file

def run_mist(num_episodes: int, num_epochs: int, device: str):
    """Run MIST training."""
    print("\n" + "="*80)
    print("  MIST TRAINING START")
    print("="*80)
    print(f"  Episodes: {num_episodes}")
    print(f"  Epochs: {num_epochs}")
    print(f"  Device: {device}")
    print(f"  Timestamp: {get_timestamp()}")
    
    log_file = RESULTS_DIR / f"mist_{get_timestamp()}.log"
    
    cmd = [
        "python", "mist_pipeline.py",
        "--num-episodes", str(num_episodes),
        "--num-epochs", str(num_epochs),
        "--device", device
    ]
    
    with open(log_file, 'w') as f:
        f.write(f"MIST Training Log\n")
        f.write(f"Started: {get_timestamp()}\n")
        f.write(f"Command: {' '.join(cmd)}\n")
        f.write("="*80 + "\n\n")
        f.flush()
        
        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.STDOUT,
            text=True
        )
    
    print(f"\n✓ MIST training complete (exit code: {result.returncode})")
    print(f"  Log: {log_file}")
    
    return result.returncode == 0, log_file

def main():
    parser = argparse.ArgumentParser(description='Overnight training comparison')
    parser.add_argument('--mode', type=str, default='both', 
                       choices=['baseline', 'mist', 'both'],
                       help='Which training to run')
    parser.add_argument('--num-episodes', type=int, default=100,
                       help='Number of episodes')
    parser.add_argument('--num-epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda)')
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("  BASELINE vs MIST - OVERNIGHT COMPARISON")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Mode: {args.mode}")
    print(f"  Episodes: {args.num_episodes}")
    print(f"  Epochs: {args.num_epochs}")
    print(f"  Device: {args.device}")
    print(f"  Results dir: {RESULTS_DIR}")
    print(f"  Started: {get_timestamp()}")
    
    results = {}
    
    try:
        if args.mode in ['baseline', 'both']:
            success, log_file = run_baseline(args.num_episodes, args.num_epochs, args.device)
            results['baseline'] = {
                'success': success,
                'log': str(log_file)
            }
        
        if args.mode in ['mist', 'both']:
            success, log_file = run_mist(args.num_episodes, args.num_epochs, args.device)
            results['mist'] = {
                'success': success,
                'log': str(log_file)
            }
    
    except Exception as e:
        print(f"\n✗ Error during training: {e}")
        results['error'] = str(e)
    
    # Summary
    print("\n" + "="*80)
    print("  TRAINING COMPLETE")
    print("="*80)
    print(f"\nSummary:")
    print(json.dumps(results, indent=2))
    
    summary_file = RESULTS_DIR / f"summary_{get_timestamp()}.json"
    with open(summary_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nSummary saved to: {summary_file}")
    
    # Advice
    print("\n" + "="*80)
    print("  NEXT STEPS")
    print("="*80)
    print(f"""
1. Check logs in {RESULTS_DIR}:
   - baseline_*.log: Baseline training output
   - mist_*.log: MIST training output
   
2. Models saved to:
   - baseline_checkpoints/baseline_*.pt: Baseline policy networks
   - checkpoints/: MIST model checkpoints
   
3. Results available in:
   - baseline_checkpoints/: Baseline test results
   - results/: MIST test results
   
4. To compare:
   python analyze_results.py baseline_checkpoints/ results/
""")

if __name__ == '__main__':
    main()
