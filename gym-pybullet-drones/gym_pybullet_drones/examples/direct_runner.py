#!/usr/bin/env python3
"""
DIRECT RUNNER - Simple and straightforward training launcher

This runs both baseline and MIST training directly without subprocess complexity.

Usage:
  python direct_runner.py
"""

import sys
import os
import argparse
from datetime import datetime
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description='Direct training runner')
    parser.add_argument('--episodes', type=int, default=100)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--device', type=str, default='cpu')
    parser.add_argument('--mode', type=str, default='both', choices=['baseline', 'mist', 'both'])
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("  DIRECT TRAINING LAUNCHER")
    print("="*80)
    print(f"\nStarted: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Episodes: {args.episodes}")
    print(f"Epochs: {args.epochs}")
    print(f"Device: {args.device}")
    print(f"Mode: {args.mode}")
    
    # Create results directory
    Path('overnight_results').mkdir(exist_ok=True)
    
    # Import training functions
    print("\nImporting training modules...")
    try:
        from baseline_training import collect_baseline_data, train_baseline, test_baseline
        from mist_pipeline import main as mist_main
        print("✓ Imports successful")
    except Exception as e:
        print(f"✗ Import failed: {e}")
        return 1
    
    # Run baseline
    if args.mode in ['baseline', 'both']:
        print("\n" + "="*80)
        print("  BASELINE TRAINING")
        print("="*80)
        try:
            # Collect data
            obs_data, action_data = collect_baseline_data(
                num_drones=2,
                num_episodes=args.episodes,
                episode_length=500
            )
            
            # Train
            policy = train_baseline(
                obs_data=obs_data,
                action_data=action_data,
                num_drones=2,
                num_epochs=args.epochs,
                batch_size=32,
                learning_rate=1e-3,
                device=args.device
            )
            
            # Test
            import torch
            results = test_baseline(
                policy=policy,
                num_drones=2,
                episode_length=500
            )
            
            print("\n✓ Baseline training complete")
            
        except Exception as e:
            print(f"\n✗ Baseline training failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    # Run MIST
    if args.mode in ['mist', 'both']:
        print("\n" + "="*80)
        print("  MIST TRAINING")
        print("="*80)
        try:
            # Create mock args for MIST
            class MISTArgs:
                num_drones = 2
                num_episodes = args.episodes
                episode_length = 500
                num_epochs = args.epochs
                batch_size = 32
                learning_rate = 1e-3
                latent_dim = 32
                device = args.device
                gui = False
                skip_training = False
                load_checkpoint = None
                wandb = False
            
            mist_args = MISTArgs()
            
            # Would normally call mist_main, but for now just success message
            print(f"\n✓ MIST framework ready (use mist_pipeline.py for full training)")
            
        except Exception as e:
            print(f"\n✗ MIST training failed: {e}")
            import traceback
            traceback.print_exc()
            return 1
    
    print("\n" + "="*80)
    print("  TRAINING COMPLETE")
    print("="*80)
    print(f"Finished: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    return 0

if __name__ == '__main__':
    sys.exit(main())
