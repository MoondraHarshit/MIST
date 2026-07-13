# MIST: Meta-Learning Latent State Transitions for Implicit Recovery in Multi-Drone Payload Transport

**Harshit Moondra**

Mid-episode actuator faults in cooperative UAV transport alter the team's effective force distribution in a way that is indistinguishable from nominal dynamics in the observation space — standard MARL policies have no mechanism to adapt. MIST augments a shared MAPPO policy with a GRU-based context encoder that infers per-drone actuator health from trajectory history, enabling fault-aware force allocation without retraining.

**Key result:** MIST matches vanilla MAPPO on mean reward (−55.0 vs −54.3) while cutting per-scenario reward variance by 4–5×. Both on-policy methods outperform MADDPG on payload drift (0.383 m vs 0.521 m).

---

## Architecture

```
Trajectory History (obs + actions + residuals)
        │
        ▼
  GRU Context Encoder  ──►  z_t (32-dim latent)
                                    │
                         Health states + α_i coefficients
        │
        ▼
  MAPPO Actor (context-augmented)  ──►  RPM commands
  MAPPO Centralized Critic
```

| Component | Role |
|-----------|------|
| `ContextEncoder` | GRU mapping trajectory window → latent health state `z_t` |
| `ForceAllocator` | Context-conditioned force allocation via effectiveness coefficients `α_i` |
| `MISTMetaLearner` | 4-phase pipeline: pre-training → warmup → on-policy fine-tuning → evaluation |

**Latent warmup schedule:** Encoder contribution scales from 0 → 1 over the first 60k steps (β = 0.15 of 400k total), resolving the distribution mismatch between supervised pre-training on PD controller trajectories and on-policy rollouts. Ablation confirms this is critical — without it, the policy ignores encoder context entirely.

---

## Fault Scenarios

Faults are injected at step 100 of each 200-step episode across seven two-drone configurations:

| Config | Drone 1 | Drone 2 |
|--------|---------|---------|
| `[0,0]` | Nominal (α=1.0) | Nominal (α=1.0) |
| `[1,0]` | Degraded (α∈[0.3,0.7]) | Nominal |
| `[0,1]` | Nominal | Degraded |
| `[1,1]` | Degraded | Degraded |
| `[2,0]` | Failed (α=0.0) | Nominal |
| `[0,2]` | Nominal | Failed |
| `[2,1]` | Failed | Degraded |

---

## Repository Structure

```
MAAC/
├── gym-pybullet-drones/
│   └── gym_pybullet_drones/
│       ├── control/
│       │   ├── MISTMetaLearner.py     # Core meta-learning pipeline
│       │   ├── DSLPIDControl.py       # Crazyflie PID controller
│       │   ├── CTBRControl.py         # Body-rate controller
│       │   └── MRAC.py                # Model-reference adaptive control
│       ├── envs/
│       │   ├── MISTPayloadAviary.py   # 2-drone cooperative payload environment
│       │   └── BaseAviary.py          # Physics + simulation base
│       ├── marl/
│       │   └── mappo.py               # MAPPO implementation
│       └── examples/
│           ├── overnight_training.py  # Main launcher  ← start here
│           ├── train_comparison.py    # Orchestrates baseline vs MIST
│           ├── baseline_training.py   # Feedforward baseline (no adaptation)
│           ├── mist_pipeline.py       # MIST 4-phase training pipeline
│           └── analyze_results.py     # Post-training comparison
├── checkpoints/
│   └── mist_encoder_d2.pt             # Pre-trained encoder checkpoint
├── results/
│   ├── mist_results.json
│   ├── mappo_vs_meta_comparison.json
│   └── mist_training_history.json
└── sim_env.png
```

---

## Setup

```bash
conda create -n drones python=3.10
conda activate drones
pip install gymnasium pybullet stable-baselines3 torch numpy

cd gym-pybullet-drones
pip install -e .
```

---

## Running

All scripts run from `gym-pybullet-drones/gym_pybullet_drones/examples/`.

```bash
# Validate environment
python validate_setup.py

# Train both baseline and MIST (~8–12 hours CPU, ~1–2 hours GPU)
python overnight_training.py --episodes 100 --epochs 100 --device cpu

# Quick smoke test
python overnight_training.py --episodes 20 --epochs 20 --device cpu

# Train individually
python overnight_training.py --mode baseline
python overnight_training.py --mode mist

# Monitor progress (separate terminal)
tail -f overnight_results/baseline_*.log

# Compare results after training
python analyze_results.py baseline_checkpoints/ results/
```

---

## Results

| Method | Mean Reward | Payload Drift | Reward Std |
|--------|------------|---------------|------------|
| MADDPG | — | 0.521 m | — |
| Vanilla MAPPO | −54.3 | 0.383 m | 0.7–7.5 |
| **MIST (ours)** | **−55.0** | **0.383 m** | **0.3–1.8** |

MIST does not improve mean reward over vanilla MAPPO, but reduces per-scenario variance by 4–5× — a meaningful robustness gain in fault-prone deployment.

---

## Simulation Environment

Built on [`gym-pybullet-drones`](https://github.com/utiasDSL/gym-pybullet-drones) (Panerati et al., IROS 2021) with custom modifications for cooperative payload transport:

- Two CF2X drones rigidly attached to a 0.02 kg payload at ±0.10 m from center
- 240 Hz control via direct RPM commands (4-dim action per drone)
- Observations: 12-dim kinematic state per drone + 12-dim payload state
- Target: maintain payload at `[0, 0, 0.5]` m for 200 steps

---

## Citation

```bibtex
@article{moondra2026mist,
  title  = {MIST: Meta-Learning Latent State Transitions for
            Implicit Recovery in Multi-Drone Payload Transport},
  author = {Moondra, Harshit},
  year   = {2026}
}
```
