#!/usr/bin/env python3
"""
Pre-Training Validation Script

Checks that all dependencies and environments are set up correctly
before running overnight training.

Usage:
  python validate_setup.py
"""

import sys
import subprocess
from pathlib import Path

def check_python():
    """Check Python version."""
    version = sys.version_info
    print(f"✓ Python {version.major}.{version.minor}.{version.micro}")
    return True

def check_imports():
    """Check required packages."""
    packages = {
        'numpy': 'NumPy',
        'torch': 'PyTorch',
        'pybullet': 'PyBullet',
        'gymnasium': 'Gymnasium',
        'scipy': 'SciPy'
    }
    
    all_good = True
    for pkg, name in packages.items():
        try:
            __import__(pkg)
            print(f"✓ {name}")
        except ImportError:
            print(f"✗ {name} - NOT INSTALLED")
            all_good = False
    
    return all_good

def check_files():
    """Check required files exist."""
    files = [
        'overnight_training.py',
        'train_comparison.py',
        'baseline_training.py',
        'mist_pipeline.py',
        'analyze_results.py'
    ]
    
    all_good = True
    for f in files:
        p = Path(f)
        if p.exists():
            print(f"✓ {f}")
        else:
            print(f"✗ {f} - NOT FOUND")
            all_good = False
    
    return all_good

def check_environment():
    """Check environment directory."""
    env_dir = Path("../../envs")
    if env_dir.exists():
        print(f"✓ Environment directory exists")
        return True
    else:
        print(f"⚠ Environment directory not found - will check during run")
        return True

def check_space():
    """Check available disk space."""
    import shutil
    stat = shutil.disk_usage('.')
    available_gb = stat.free / (1024**3)
    print(f"✓ Disk space: {available_gb:.1f}GB available")
    return available_gb > 2

def main():
    print("\n" + "="*80)
    print("  PRE-TRAINING VALIDATION")
    print("="*80)
    
    print("\nChecking Python...")
    py_ok = check_python()
    
    print("\nChecking packages...")
    pkg_ok = check_imports()
    
    print("\nChecking files...")
    files_ok = check_files()
    
    print("\nChecking environment...")
    env_ok = check_environment()
    
    print("\nChecking disk space...")
    space_ok = check_space()
    
    print("\n" + "="*80)
    
    if all([py_ok, pkg_ok, files_ok, env_ok, space_ok]):
        print("  ✓ ALL CHECKS PASSED - READY FOR TRAINING")
        print("="*80)
        print("\nYou can now run:")
        print("  python overnight_training.py")
        print("\nOr for custom config:")
        print("  python overnight_training.py --episodes 100 --epochs 100 --device cpu")
        return 0
    else:
        print("  ✗ SOME CHECKS FAILED")
        print("="*80)
        print("\nPlease fix the issues above before running training")
        return 1

if __name__ == '__main__':
    sys.exit(main())
