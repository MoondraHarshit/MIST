# BASELINE vs MIST OVERNIGHT TRAINING - USER GUIDE

## Quick Start

### Option 1: Simplest (Python)
```bash
cd gym-pybullet-drones/gym_pybullet_drones/examples/
python overnight_training.py
```

### Option 2: Shell Script
```bash
cd gym-pybullet-drones/gym_pybullet_drones/examples/
bash run_overnight.sh
```

### Option 3: Custom Configuration
```bash
# Baseline only, 50 episodes, 50 epochs, on CPU
python overnight_training.py --episodes 50 --epochs 50 --device cpu --mode baseline

# MIST only, 100 episodes, 100 epochs, on GPU
python overnight_training.py --episodes 100 --epochs 100 --device cuda --mode mist

# Both with 200 episodes for production training
python overnight_training.py --episodes 200 --epochs 200 --device cuda --mode both
```

## What This Does

### Baseline Training (4-6 hours on CPU)
1. **Data Collection**: 100 episodes of hovering with failures
2. **Policy Training**: 100 epochs of behavioral cloning
3. **Testing**: 7 failure scenarios
4. **Output**: `baseline_checkpoints/baseline_model.pt`

### MIST Training (4-6 hours on CPU)
1. **Data Collection**: Same 100 episodes with failures
2. **Context Encoder Training**: 100 epochs to learn health states
3. **Testing**: 7 failure scenarios with adaptation
4. **Output**: `checkpoints/` directory with models

## Expected Results

### Baseline
- Simple feedforward policy (128-hidden-layer network)
- Trains on behavioral cloning (no failure adaptation)
- Reward ~-1.5, Drift ~0.01m across all scenarios
- Baseline for comparison

### MIST
- GRU-based context encoder (learns from trajectories)
- Infers drone health states (nominal/degraded/failed)
- Adapts force allocation based on inferred failures
- Expected: Better drift control on degraded/failed scenarios

## File Structure

```
examples/
├── overnight_training.py          ← MAIN LAUNCHER (use this!)
├── train_comparison.py            ← Runs both training pipelines
├── baseline_training.py           ← Baseline policy training
├── mist_pipeline.py              ← MIST meta-learning pipeline
├── analyze_results.py            ← Compare results after training
└── run_overnight.sh              ← Bash version
```

## Outputs After Training

```
examples/
├── overnight_results/                     ← Training logs
│   ├── baseline_*.log                    ← Baseline output
│   ├── mist_*.log                        ← MIST output
│   └── summary_*.json                    ← Training summary
├── baseline_checkpoints/                  ← Baseline results
│   ├── baseline_*.pt                     ← Saved models
│   └── (test results)
└── results/                               ← MIST results
    ├── checkpoints/                      ← MIST models
    └── (test logs)
```

## After Training Completes

1. **Check Logs**:
   ```bash
   cat overnight_results/baseline_*.log | tail -50
   cat overnight_results/mist_*.log | tail -50
   ```

2. **Compare Results**:
   ```bash
   python analyze_results.py baseline_checkpoints/ results/
   ```

3. **Load and Test Models**:
   ```python
   import torch
   from examples.baseline_training import BaselinePolicy
   
   model = BaselinePolicy(obs_dim=24, action_dim=4, num_drones=2)
   model.load_state_dict(torch.load('baseline_checkpoints/baseline_*.pt'))
   ```

## Key Metrics to Compare

| Metric | Unit | Better | Baseline | MIST |
|--------|------|--------|----------|------|
| Avg Reward | - | higher | -1.5 | ? |
| Payload Drift | m | lower | 0.013 | ? |
| Avg Velocity | m/s | ~0 | 0.013 | ? |
| Variance | - | lower | 0.0 | ? |

Lower variance across failure scenarios indicates better **robustness**.

## System Requirements

- **CPU Only**: 8-12 hours, ~4GB RAM
- **GPU (CUDA)**: 1-2 hours, 2-4GB VRAM
- **Storage**: ~2GB for logs and checkpoints

## Troubleshooting

### "Command not found: python"
Use `python3` instead or activate conda:
```bash
eval "$(conda shell.bash hook)"
conda activate drones
python overnight_training.py
```

### "Out of memory"
- Reduce episodes: `--episodes 50`
- Reduce batch size in code (baseline_training.py, mist_pipeline.py)
- Use CPU: `--device cpu`

### "CUDA out of memory"
Switch to CPU:
```bash
python overnight_training.py --device cpu
```

### Training seems stuck
Check logs:
```bash
tail -f overnight_results/baseline_*.log
tail -f overnight_results/mist_*.log
```

## Configuration Recommendations

### Quick Test (1-2 hours)
```bash
python overnight_training.py --episodes 20 --epochs 20 --device cpu
```

### Proper Overnight (8-12 hours)
```bash
python overnight_training.py --episodes 100 --epochs 100 --device cpu
```

### Production Training (GPU, 1-2 hours)
```bash
python overnight_training.py --episodes 150 --epochs 150 --device cuda
```

## Notes

- Both training runs use the **same failure scenarios** for fair comparison
- Baseline = baseline approach (no failure detection)
- MIST = meta-learning approach (learns to infer and adapt)
- Results saved automatically with timestamps
- Safe to interrupt (press Ctrl+C) - previous logs preserved

## Questions?

Check the training logs for detailed output and error messages. All model development code is in:
- Baseline: `examples/baseline_training.py`
- MIST: `control/MISTMetaLearner.py`, `control/ContextEncoder.py`, `control/ForceAllocator.py`
