"""MIST Framework - Quick Reference Guide

Run this file to understand the structure and get started quickly.
"""

QUICK_START = """
╔════════════════════════════════════════════════════════════════════════════╗
║                    MIST FRAMEWORK - QUICK START GUIDE                     ║
╚════════════════════════════════════════════════════════════════════════════╝

1. VERIFY INSTALLATION
   └─ python test_mist.py
      ✓ Tests all components (2-3 min)

2. RUN FULL PIPELINE
   └─ python mist_pipeline.py --num-episodes 20 --num-epochs 50
      ✓ Complete training + testing (30+ min)

3. QUICK TEST WITH GUI
   └─ python mist_pipeline.py --num-episodes 5 --gui
      ✓ Visualize drone payload transport

4. LOAD TRAINED MODEL
   └─ python mist_pipeline.py --skip-training --load-checkpoint checkpoints/mist_encoder_d2.pt

5. USE GPU FOR SPEED
   └─ python mist_pipeline.py --device cuda --num-episodes 50

═══════════════════════════════════════════════════════════════════════════════
COMMAND LINE OPTIONS
═══════════════════════════════════════════════════════════════════════════════

mist_pipeline.py options:
  --num-drones N          Number of drones (default: 2)
  --num-episodes N        Episodes to collect (default: 20)
  --episode-length N      Steps per episode (default: 500)
  --num-epochs N          Training epochs (default: 50)
  --batch-size N          Batch size (default: 32)
  --learning-rate LR      Learning rate (default: 1e-3)
  --latent-dim D          Context latent dim (default: 32)
  --gui                   Show PyBullet GUI
  --device {cpu,cuda}     Compute device (default: cpu)
  --skip-training         Skip data collection & training
  --load-checkpoint PATH  Load pretrained encoder
  --wandb                 Log to Weights & Biases

═══════════════════════════════════════════════════════════════════════════════
FILE STRUCTURE
═══════════════════════════════════════════════════════════════════════════════

envs/
  ├── MISTPayloadAviary.py     ← Environment with wrench/physics
  └── PayloadAviary.py          ← Basic payload extension

control/
  ├── ContextEncoder.py         ← GRU health state predictor
  ├── ForceAllocator.py         ← QP force allocation solver
  └── MISTMetaLearner.py        ← Training pipeline

examples/
  ├── mist_pipeline.py          ← Full training script (RUN THIS)
  ├── test_mist.py              ← Quick tests (RUN THIS FIRST)
  ├── payload.py                ← Simple payload example
  ├── MIST_README.md            ← Detailed documentation
  └── MIST_QUICKREF.md          ← This file

assets/
  └── payload.urdf              ← Payload model (0.2m cube, 1kg)

═══════════════════════════════════════════════════════════════════════════════
WHAT EACH COMPONENT DOES
═══════════════════════════════════════════════════════════════════════════════

MISTPayloadAviary
  ✓ Simulates multi-drone payload transport using PyBullet
  ✓ Computes Newton-Euler payload dynamics
  ✓ Calculates grasp matrix G that maps drone forces to payload wrench
  ✓ Tracks residual dynamics (unaccounted forces due to failures)
  ✓ Manages agent health states: 0=nominal, 1=degraded, 2=failed
  ✓ Stores trajectory history for learning

ContextEncoder (GRU-based)
  ✓ Takes history of observations, actions, residuals
  ✓ Outputs latent embedding z_t
  ✓ Predicts health state per drone: 0/1/2
  ✓ Predicts effectiveness coefficients: α_i ∈ [0, 1]
  ✓ Trained to explain residual dynamics

ForceAllocator
  ✓ Solves: min ||G(b̂)u - W_des||²_Q + u^T R u
  ✓ Uses context-conditioned grasp matrix G(b̂)
  ✓ Enforces force limits: ||f_i|| ≤ f_max
  ✓ Converts forces to RPM commands

MISTMetaLearner
  ✓ Orchestrates entire pipeline
  ✓ Collects data with random failures
  ✓ Trains context encoder
  ✓ Tests adaptation on new failure scenarios

═══════════════════════════════════════════════════════════════════════════════
KEY CONCEPTS
═══════════════════════════════════════════════════════════════════════════════

Health States:
  0 = NOMINAL       Full thrust capability
  1 = DEGRADED      Reduced effectiveness (ρ_i ∈ [0.3, 0.7])
  2 = FAILED        No thrust (α_i = 0)

Grasp Matrix (G):
  Maps individual drone forces to payload wrench
  W = G @ u
  where W = [F_x, F_y, F_z, τ_x, τ_y, τ_z] is 6D wrench
  and u = [f_1x, f_1y, f_1z, f_2x, f_2y, f_2z] are stacked forces

Wrench:
  Payload forces (F_x, F_y, F_z) and torques (τ_x, τ_y, τ_z)
  Computed from Newton-Euler: M_p a_p = ΣF_i and I_p α_p = Σr_i × F_i

Residual Dynamics:
  r = W_observed - W_predicted
  Represents forces not explained by current force commands
  Caused by failures, unmodeled dynamics, or disturbances

Effectiveness Coefficients (α_i):
  Scale grasp matrix: G(b̂) = G @ diag([α_1, α_1, α_1, α_2, α_2, α_2, ...])
  Nominal: α_i = 1.0
  Degraded: α_i ∈ [0.3, 0.7]
  Failed: α_i = 0.0

═══════════════════════════════════════════════════════════════════════════════
EXPECTED RESULTS
═══════════════════════════════════════════════════════════════════════════════

Nominal Configuration (both drones healthy):
  ✓ Avg reward: > 0
  ✓ Payload drift: < 0.1 m
  ✓ Stability: Smooth, minimal oscillation

Degraded Configuration (one drone reduced thrust):
  ✓ Avg reward: > -0.5
  ✓ Payload drift: < 0.3 m
  ✓ System compensates by increasing other drone's thrust

Failed Configuration (one drone out):
  ✓ System should still transport payload
  ✓ Reward degraded but not catastrophic
  ✓ Requires immediate health inference

═══════════════════════════════════════════════════════════════════════════════
COMMON WORKFLOWS
═══════════════════════════════════════════════════════════════════════════════

Workflow 1: Train from Scratch
  $ python mist_pipeline.py --num-episodes 30 --num-epochs 100 --batch-size 32

Workflow 2: Quick Prototype
  $ python mist_pipeline.py --num-episodes 5 --num-epochs 10 --gui

Workflow 3: Use Pre-trained Model
  $ python mist_pipeline.py --skip-training --load-checkpoint checkpoints/mist_encoder_d2.pt

Workflow 4: Analyze Specific Failure
  See MISTMetaLearner.test_adaptation() for custom testing

Workflow 5: Deploy on Hardware
  Export context encoder and force allocator, integrate with Crazyflie firmware

═══════════════════════════════════════════════════════════════════════════════
TROUBLESHOOTING
═══════════════════════════════════════════════════════════════════════════════

Problem: "ModuleNotFoundError: No module named 'torch'"
  → pip install torch

Problem: Training is slow
  → Use GPU: python mist_pipeline.py --device cuda
  → Reduce episodes: --num-episodes 10
  → Reduce epochs: --num-epochs 20

Problem: Out of memory
  → Reduce batch size: --batch-size 16
  → Reduce episode length: episode_length shorter
  → Reduce num_episodes

Problem: Low performance in testing
  → Increase training data: --num-episodes 50
  → Increase training time: --num-epochs 100
  → Use larger model: --latent-dim 64
  → Adjust learning rate: --learning-rate 5e-3

Problem: PyBullet visualization issues
  → Remove --gui flag, run headless
  → Check display connection if running remote

═══════════════════════════════════════════════════════════════════════════════
NEXT STEPS
═══════════════════════════════════════════════════════════════════════════════

1. Run test_mist.py to verify installation
2. Start with small pipeline: mist_pipeline.py --num-episodes 5 --num-epochs 10
3. Read MIST_README.md for detailed documentation
4. Experiment with hyperparameters
5. Extend to 3+ drones or custom payloads
6. Integrate with real robots (Crazyflie)

═══════════════════════════════════════════════════════════════════════════════
"""

if __name__ == "__main__":
    print(QUICK_START)
