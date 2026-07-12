"""
# MIST: Meta-Learning Latent State Transitions for Multi-Drone Payload Transport

This directory contains the complete implementation of the MIST framework for
cooperative multi-drone payload transport with implicit failure recovery.

## Overview

MIST uses meta-learning to enable rapid adaptation of multi-drone teams to
agent failures during cooperative payload transport. The key components are:

1. **MISTPayloadAviary**: Extended environment with wrench tracking and health states
2. **ContextEncoder**: GRU-based encoder that infers agent health from trajectories
3. **ForceAllocator**: Solves context-conditioned force allocation using the grasp matrix
4. **MISTMetaLearner**: Meta-learning training and adaptation pipeline

## Installation

Ensure you have the required dependencies:

```bash
# Core dependencies (assumed already installed)
pip install numpy scipy torch gymnasium pybullet

# Optional: for logging to Weights & Biases
pip install wandb
```

## Quick Start

### 1. Run Quick Test (2-3 minutes)

Verify all components are working:

```bash
cd gym_pybullet_drones/examples
python test_mist.py
```

This tests:
- Basic environment functionality
- Trajectory history collection
- Health state injection
- Wrench computation
- Context encoder initialization
- Force allocator

### 2. Run Full Pipeline (30+ minutes)

Train and test the complete MIST framework:

```bash
python mist_pipeline.py \
  --num-drones 2 \
  --num-episodes 20 \
  --episode-length 500 \
  --num-epochs 50 \
  --batch-size 32 \
  --learning-rate 1e-3
```

### 3. Quick Training with GUI (visualization)

```bash
python mist_pipeline.py \
  --num-episodes 5 \
  --num-epochs 20 \
  --gui
```

## Key Components

### MISTPayloadAviary Environment

Extended BaseRLAviary with:
- **Payload Physics**: Newton-Euler dynamics tracking
- **Grasp Matrix**: Maps drone forces to payload wrench (W = G @ u)
- **Residual Dynamics**: Computes unaccounted forces (r = W_obs - W_pred)
- **Health States**: 0=nominal, 1=degraded, 2=failed
- **Trajectory Buffer**: Stores observation/action history for context encoding

Key methods:
```python
env = MISTPayloadAviary(num_drones=2, payload_mass=1.0, history_size=20)
obs, info = env.reset()

# Get trajectory history for context encoder
obs_hist, action_hist, residual_hist = env.getTrajectoryHistory()

# Inject agent failures
env.setAgentHealth(drone_id=0, health_state=1)  # Degrade drone 0

# Get grasp matrix
G = env._computeGraspMatrix()  # Shape: (6, 3*num_drones)

# Get wrench (forces and torques)
force, torque = env._computePayloadWrench()

# Compute residuals
residual = env._computeResidualDynamics(u)
```

### ContextEncoder

GRU-based neural network that infers health states from trajectory.

```python
from gym_pybullet_drones.control.ContextEncoder import ContextEncoder

encoder = ContextEncoder(
    obs_dim=12,
    action_dim=4,
    latent_dim=32,
    num_drones=2,
    num_health_states=3
)

# Inference
health_states, effectiveness = encoder.infer_health_state(
    obs_history,    # (history_size, obs_dim)
    action_history, # (history_size, num_drones, action_dim)
    residual_history # (history_size, 6)
)

# Returns:
# - health_states: (num_drones,) array of inferred states
# - effectiveness: (num_drones,) coefficients α_i in [0, 1]
```

### ForceAllocator

Solves the context-conditioned force allocation problem:

```
min ||G(b̂)u - W_des||²_Q + u^T R u
s.t. ||f_i|| <= f_max  ∀i
```

where G(b̂) is the context-conditioned grasp matrix with effectiveness coefficients.

```python
from gym_pybullet_drones.control.ForceAllocator import ForceAllocationSolver

solver = ForceAllocationSolver(num_drones=2, max_force_per_drone=12.0)

# Solve with effectiveness coefficients
forces, opt_value = solver.solve(
    grasp_matrix=G,           # (6, 6)
    desired_wrench=W_des,     # (6,)
    effectiveness=alpha       # (2,) - α_i for each drone
)

# Convert to RPM
rpm = solver.forces_to_rpm(forces)
```

### MISTMetaLearner

Complete meta-learning pipeline:

```python
from gym_pybullet_drones.control.MISTMetaLearner import MISTMetaLearner

learner = MISTMetaLearner(
    num_drones=2,
    learning_rate=1e-3,
    device='cpu'
)

# Phase 1: Collect data from diverse failure scenarios
trajectories = learner.collect_task_data(
    num_episodes=20,
    episode_length=500
)

# Phase 2: Train context encoder
learner.train_encoder(
    trajectories=trajectories,
    num_epochs=50,
    batch_size=32
)

# Phase 3: Test adaptation on new failures
summary = learner.test_adaptation(
    failure_config=np.array([1, 0]),  # Degrade drone 0
    num_steps=500
)

# Checkpoint management
learner.save_checkpoint('checkpoint.pt')
learner.load_checkpoint('checkpoint.pt')
```

## Architecture Details

### Problem Formulation (from paper)

**Payload Dynamics (Newton-Euler)**:
```
M_p ν̇_p = Σ f_i + M_p g e_3      (Force)
I_p ω̇_p = Σ r_i × f_i - ω_p × (I_p ω_p)  (Torque)
```

**Wrench**: W = [F; τ] ∈ ℝ⁶

**Grasp Matrix**: 
```
       [I₃    ...  I₃  ]
G = [r̂₁   ...  r̂ₙ ]
```
Maps individual forces to payload wrench: W = G u

**Attainable Wrench Set (AWS)**:
```
A = {W | W = G u, ||f_i|| ≤ f_max}
```
Describes force generation capability of the team.

### Context-Conditioned Approach

1. **Trajectory History**: τ_t = (o_{t-k}, a_{t-k}, ..., o_t, a_t)
2. **Context Encoding**: z_t = g_φ(τ_t) [GRU network]
3. **Health Inference**: b̂_t = argmax q_ψ(b | τ_t)
4. **Effectiveness Coefficients**: α_i ∈ {1.0, ρ∈[0,1], 0} for {nominal, degraded, failed}
5. **Context-Conditioned Grasp Matrix**:
   ```
   G(b̂) = [α₁I₃  ...  αₙI₃]
           [α₁r̂₁ ...  αₙr̂ₙ]
   ```
6. **Adapted Force Allocation**: u* = argmin ||G(b̂)u - W_des||²_Q + u^T R u

## File Structure

```
gym_pybullet_drones/
├── envs/
│   ├── MISTPayloadAviary.py      # Environment with wrench tracking
│   └── PayloadAviary.py           # Basic payload environment
├── control/
│   ├── ContextEncoder.py          # GRU-based health state encoder
│   ├── ForceAllocator.py          # Force allocation solver
│   └── MISTMetaLearner.py         # Training and adaptation pipeline
└── examples/
    ├── mist_pipeline.py           # Full training and testing pipeline
    ├── test_mist.py               # Quick-start tests
    └── payload.py                 # Simple payload example
```

## Training Pipeline

```
1. DATA COLLECTION
   - Run episodes with random failure scenarios
   - Collect obs, actions, residuals for each drone
   - Build task distribution {0→nominal, 1→degraded, 2→failed}

2. ENCODER TRAINING
   - GRU processes trajectory history
   - Predicts health state (classification loss)
   - Optimizes effectiveness coefficients (regression)
   - Validates residual dynamics reconstruction

3. META-LEARNING
   - For each task (failure scenario):
     * Encode trajectory → infer health
     * Adapt grasp matrix with effectiveness
     * Adjust force allocation and policy
   - Minimize cumulative loss over task distribution

4. TESTING & EVALUATION
   - Test on unseen failure configurations
   - Measure payload tracking error, stability, energy
   - Verify rapid adaptation from limited trajectories
```

## Usage Examples

### Example 1: Train and Evaluate

```bash
python mist_pipeline.py \
  --num-drones 2 \
  --num-episodes 10 \
  --episode-length 500 \
  --num-epochs 50 \
  --learning-rate 1e-3 \
  --latent-dim 32 \
  --batch-size 32
```

### Example 2: Skip Training, Load Checkpoint

```bash
python mist_pipeline.py \
  --skip-training \
  --load-checkpoint checkpoints/mist_encoder_d2.pt \
  --num-drones 2
```

### Example 3: Visualize with GUI

```bash
python mist_pipeline.py \
  --gui \
  --num-episodes 2 \
  --num-epochs 10
```

### Example 4: Use GPU if available

```bash
python mist_pipeline.py \
  --device cuda \
  --num-episodes 50 \
  --num-epochs 100
```

### Example 5: Log to Weights & Biases

```bash
python mist_pipeline.py \
  --wandb \
  --num-episodes 20
```

## Output Files

- **checkpoints/**: Saved model weights
  - `mist_encoder_d2.pt`: Trained context encoder
- **logs/**: Training logs (if using wandb)
- **results/**: Test results and metrics

## Performance Metrics

The framework evaluates:

1. **Payload Position Tracking**: How close payload stays to target
2. **Payload Stability**: Orientation and angular velocity
3. **Coordination Quality**: Force allocation feasibility
4. **Adaptation Speed**: How quickly system recovers from failures
5. **Robustness**: Performance across different failure modes

Expected results:
- **Nominal case**: Avg reward > 0, drift < 0.1m
- **Degraded case**: Avg reward > -0.5, drift < 0.3m
- **Failed case**: System can compensate with remaining drones

## Troubleshooting

### Issue: Out of memory
**Solution**: Reduce num_episodes, episode_length, or batch_size

### Issue: Slow training
**Solution**: Use GPU (--device cuda), reduce num_epochs, or simplify encoder

### Issue: Poor adaptation
**Solution**: 
- Increase training data (num_episodes)
- Increase encoder complexity (--latent-dim 64)
- Tune learning rate
- Check grasp matrix computation

### Issue: PyTorch not installed
**Solution**: 
```bash
pip install torch  # CPU
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118  # GPU
```

## References

The implementation is based on:

1. Payload dynamics: Newton-Euler equations for rigid bodies
2. Grasp matrix: Robotics manipulation literature (Murray, Sastry, Zexiang)
3. Meta-learning: MAML and probabilistic context methods
4. Force allocation: QP-based wrench control
5. Multi-agent coordination: Distributed control theory

## Citation

If you use this implementation, please cite:

```bibtex
@inproceedings{moondra2026mist,
  title={MIST: Meta-Learning Latent State Transitions for Implicit Recovery in Multi-Drone Payload Transport},
  author={Moondra, Harshit},
  year={2026}
}
```

## Future Extensions

1. **Adaptive Grasp Matrix**: Learn attachment points during training
2. **Distributed Control**: Decentralized health inference per drone
3. **Visual Feedback**: Use camera observations for state estimation
4. **Trajectory Planning**: Generate desired wrenches for complex maneuvers
5. **Hardware Deployment**: Integration with real Crazyflie drones
6. **Multi-Payload**: Handle multiple independent payloads
7. **Failure Prediction**: Proactive adaptation before failures occur

## Authors

- Framework implementation: MIST Development Team
- Original concept and paper: Harshit Moondra

## License

Same as gym-pybullet-drones
"""
