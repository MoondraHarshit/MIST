#!/usr/bin/env python3
"""
Analysis Script - Compare Baseline vs MIST Results

Analyzes results from both baseline and MIST training runs.

Usage:
  python analyze_results.py baseline_checkpoints/ results/
"""

import sys
import json
import numpy as np
from pathlib import Path
from tabulate import tabulate

def load_results(results_dir):
    """Load results from a directory."""
    results_dir = Path(results_dir)
    results = {}
    
    # Look for summary or result files
    for json_file in results_dir.glob("*.json"):
        if "summary" in json_file.name or "results" in json_file.name:
            with open(json_file) as f:
                data = json.load(f)
                if isinstance(data, dict):
                    results.update(data)
    
    return results

def main():
    if len(sys.argv) < 3:
        print(__doc__)
        print("\nExample:")
        print("  python analyze_results.py baseline_checkpoints/ results/")
        sys.exit(1)
    
    baseline_dir = Path(sys.argv[1])
    mist_dir = Path(sys.argv[2])
    
    print("\n" + "="*80)
    print("  BASELINE vs MIST COMPARISON ANALYSIS")
    print("="*80)
    
    # Load results
    baseline_results = load_results(baseline_dir)
    mist_results = load_results(mist_dir)
    
    print("\n" + "="*80)
    print("  BASELINE RESULTS")
    print("="*80)
    if baseline_results:
        print(json.dumps(baseline_results, indent=2))
    else:
        print("No results found in", baseline_dir)
    
    print("\n" + "="*80)
    print("  MIST RESULTS")
    print("="*80)
    if mist_results:
        print(json.dumps(mist_results, indent=2))
    else:
        print("No results found in", mist_dir)
    
    print("\n" + "="*80)
    print("  COMPARISON SUMMARY")
    print("="*80)
    print("""
To view detailed results:
1. Check baseline_checkpoints/ for baseline test metrics
2. Check results/ for MIST test metrics
3. Compare across failure scenarios

Key metrics to compare:
- Average Reward: higher is better
- Payload Drift: lower is better (m)
- Average Velocity: stability metric (m/s)
- Performance variance: lower is more consistent
""")

if __name__ == '__main__':
    main()
