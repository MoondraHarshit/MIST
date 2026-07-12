#!/usr/bin/env python3
"""
SIMPLE OVERNIGHT TRAINING LAUNCHER
Run this to start both baseline and MIST training overnight.

Usage:
  python overnight_training.py
  
Or with custom settings:
  python overnight_training.py --episodes 100 --epochs 100 --device cpu
  
Configuration defaults:
  - Episodes: 100 (for proper convergence)
  - Epochs: 100 (for thorough training)
  - Device: cpu (use 'cuda' if available)
  
Expected duration: 8-12 hours on CPU, 1-2 hours on GPU
"""

import subprocess
import argparse
import sys
from datetime import datetime

def main():
    parser = argparse.ArgumentParser(
        description='Overnight training for baseline and MIST',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('--episodes', type=int, default=100, help='Number of episodes')
    parser.add_argument('--epochs', type=int, default=100, help='Number of epochs')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    parser.add_argument('--mode', type=str, default='both', choices=['baseline', 'mist', 'both'],
                       help='Which training to run')
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("  BASELINE vs MIST - OVERNIGHT TRAINING")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Epochs: {args.epochs}")
    print(f"  Device: {args.device}")
    print(f"  Mode: {args.mode}")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nEstimated duration:")
    if args.device == 'cpu':
        if args.mode == 'both':
            print(f"  Baseline: ~4-6 hours")
            print(f"  MIST: ~4-6 hours")
            print(f"  Total: ~8-12 hours")
        else:
            print(f"  {args.mode}: ~4-6 hours")
    else:
        if args.mode == 'both':
            print(f"  Baseline: ~30-60 minutes")
            print(f"  MIST: ~30-60 minutes")
            print(f"  Total: ~1-2 hours")
        else:
            print(f"  {args.mode}: ~30-60 minutes")
    
    print("\n" + "-"*80)
    print("Starting training...")
    print("-"*80 + "\n")
    
    cmd = [
        sys.executable, "train_comparison.py",
        "--num-episodes", str(args.episodes),
        "--num-epochs", str(args.epochs),
        "--device", args.device,
        "--mode", args.mode
    ]
    
    result = subprocess.run(cmd)
    
    if result.returncode == 0:
        print("\n" + "="*80)
        print("  TRAINING SUCCESSFUL")
        print("="*80)
        print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("\nNext steps:")
        print("  1. Check logs in overnight_results/")
        print("  2. Review results in baseline_checkpoints/ and results/")
        print("  3. Run: python analyze_results.py baseline_checkpoints/ results/")
    else:
        print("\n" + "="*80)
        print("  TRAINING FAILED")
        print("="*80)
        print(f"Exit code: {result.returncode}")
        print("\nCheck logs for details")
    
    return result.returncode

if __name__ == '__main__':
    sys.exit(main())
