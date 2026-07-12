"""Quick-start test for MIST framework.

A simplified version that runs a single test episode with the PayloadAviary
to verify the environment and pipeline are working correctly.
"""

import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.envs.MISTPayloadAviary import MISTPayloadAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


def test_basic_environment():
    """Test basic PayloadAviary functionality."""
    print("\n" + "="*80)
    print("  TEST 1: Basic Environment Functionality")
    print("="*80)
    
    print("\nInitializing MISTPayloadAviary with 2 drones...")
    
    env = MISTPayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=2,
        initial_xyzs=np.array([[-0.5, 0, 1], [0.5, 0, 1]]),
        physics=Physics.PYB,
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM,
        payload_mass=1.0,
        history_size=20
    )
    
    print("✓ Environment created")
    
    print(f"  - Action space shape: {env.action_space.shape}")
    print(f"  - Observation space shape: {env.observation_space.shape}")
    
    obs, info = env.reset()
    print(f"✓ Environment reset. Initial obs shape: {obs.shape}")
    
    # Run a few steps
    print("\nRunning 100 simulation steps...")
    total_reward = 0
    
    for step in range(100):
        action = np.ones((2, 4)) * 0.02  # Small lift action
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward.sum()
        
        if (step + 1) % 25 == 0:
            print(f"  Step {step+1}/100, Cumulative reward: {total_reward:.2f}")
        
        if terminated or truncated:
            break
    
    env.close()
    print("✓ Environment step and close successful\n")


def test_trajectory_history():
    """Test trajectory history collection."""
    print("="*80)
    print("  TEST 2: Trajectory History Collection")
    print("="*80)
    
    print("\nRunning environment and collecting trajectory history...")
    
    env = MISTPayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=2,
        gui=False,
        history_size=20
    )
    
    obs, info = env.reset()
    
    for step in range(50):
        action = np.ones((2, 4)) * 0.01
        obs, reward, terminated, truncated, info = env.step(action)
        
        if step % 10 == 0:
            obs_hist, action_hist, residual_hist = env.getTrajectoryHistory()
            print(f"  Step {step+1}:")
            print(f"    - Obs history shape: {obs_hist.shape}")
            print(f"    - Action history shape: {action_hist.shape}")
            print(f"    - Residual history shape: {residual_hist.shape}")
        
        if terminated or truncated:
            break
    
    env.close()
    print("✓ Trajectory history collection successful\n")


def test_health_states():
    """Test health state injection and inference."""
    print("="*80)
    print("  TEST 3: Health State Injection")
    print("="*80)
    
    print("\nTesting health state configuration...")
    
    env = MISTPayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=2,
        gui=False
    )
    
    obs, info = env.reset()
    
    # Set different health states
    print("\nConfiguring health states:")
    print("  Drone 0: NOMINAL (0)")
    print("  Drone 1: DEGRADED (1)")
    
    env.setAgentHealth(0, 0)  # Nominal
    env.setAgentHealth(1, 1)  # Degraded
    
    print(f"\n✓ Health states set:")
    print(f"  - Drone health states: {env.health_states}")
    print(f"  - Effectiveness coefficients: {env.effectiveness}")
    
    # Run a few steps
    for step in range(30):
        action = np.ones((2, 4)) * 0.01
        obs, reward, terminated, truncated, info = env.step(action)
    
    env.close()
    print("✓ Health state configuration successful\n")


def test_wrench_computation():
    """Test grasp matrix and wrench computation."""
    print("="*80)
    print("  TEST 4: Wrench and Force Allocation")
    print("="*80)
    
    print("\nTesting grasp matrix and wrench computation...")
    
    env = MISTPayloadAviary(
        drone_model=DroneModel.CF2X,
        num_drones=2,
        gui=False
    )
    
    obs, info = env.reset()
    
    # Compute grasp matrix
    print("\nComputing grasp matrix...")
    G = env._computeGraspMatrix()
    print(f"✓ Grasp matrix shape: {G.shape}")
    print(f"  Expected: (6, 6) for 2 drones")
    
    # Compute payload wrench
    print("\nComputing payload wrench...")
    force, torque = env._computePayloadWrench()
    print(f"✓ Force: {force}")
    print(f"✓ Torque: {torque}")
    
    # Compute residual
    print("\nComputing residual dynamics...")
    u = np.array([0, 0, 5, 0, 0, 5])  # 5N per drone
    residual = env._computeResidualDynamics(u)
    print(f"✓ Residual wrench shape: {residual.shape}")
    print(f"  Residual: {residual}")
    
    env.close()
    print("✓ Wrench and force computation successful\n")


def test_context_encoder():
    """Test context encoder initialization."""
    print("="*80)
    print("  TEST 5: Context Encoder Initialization")
    print("="*80)
    
    print("\nInitializing context encoder...")
    
    try:
        import torch
        from gym_pybullet_drones.control.ContextEncoder import ContextEncoder
        
        encoder = ContextEncoder(
            obs_dim=12,
            action_dim=4,
            latent_dim=32,
            hidden_dim=64,
            num_drones=2,
            num_health_states=3
        )
        
        print("✓ Context encoder created")
        print(f"  - Latent dimension: 32")
        print(f"  - Hidden dimension: 64")
        print(f"  - Num drones: 2")
        print(f"  - Num health states: 3")
        
        # Test forward pass with dummy data
        print("\nTesting forward pass with dummy data...")
        obs_history = torch.randn(1, 20, 12)  # batch=1, history=20, obs=12
        action_history = torch.randn(1, 20, 2, 4)  # batch=1, history=20, drones=2, actions=4
        residual_history = torch.randn(1, 20, 6)  # batch=1, history=20, wrench=6
        
        latent, health_logits, effectiveness = encoder(
            obs_history, action_history, residual_history
        )
        
        print("✓ Forward pass successful")
        print(f"  - Latent shape: {latent.shape}")
        print(f"  - Health logits shape: {health_logits.shape}")
        print(f"  - Effectiveness shape: {effectiveness.shape}")
        
    except ImportError:
        print("⚠ PyTorch not available, skipping context encoder test")
    
    print()


def test_force_allocator():
    """Test force allocation solver."""
    print("="*80)
    print("  TEST 6: Force Allocator")
    print("="*80)
    
    print("\nInitializing force allocator...")
    
    try:
        from gym_pybullet_drones.control.ForceAllocator import ForceAllocationSolver
        
        solver = ForceAllocationSolver(
            num_drones=2,
            max_force_per_drone=12.0,
            Q_weight=1.0,
            R_weight=0.01
        )
        
        print("✓ Force allocator created")
        
        # Create dummy grasp matrix (6x6 for 2 drones)
        G = np.random.randn(6, 6)
        desired_wrench = np.array([0, 0, 20, 0, 0, 0])  # Lift payload
        
        print("\nSolving force allocation problem...")
        forces, opt_value = solver.solve(G, desired_wrench)
        
        print(f"✓ Force allocation solved")
        print(f"  - Optimal forces shape: {forces.shape}")
        print(f"  - Optimization value: {opt_value:.3f}")
        print(f"  - Allocated forces: {forces}")
        
        # Allocate to drones
        per_drone_forces, magnitudes = solver.allocate_to_drones(forces)
        print(f"✓ Force magnitudes per drone: {magnitudes}")
        
    except ImportError:
        print("⚠ scipy not available, skipping force allocator test")
    
    print()


def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("  MIST FRAMEWORK - QUICK START TESTING")
    print("="*80)
    
    try:
        test_basic_environment()
        test_trajectory_history()
        test_health_states()
        test_wrench_computation()
        test_context_encoder()
        test_force_allocator()
        
        print("="*80)
        print("  ALL TESTS PASSED ✓")
        print("="*80)
        print("\nNext steps:")
        print("  1. Run the full pipeline: python examples/mist_pipeline.py")
        print("  2. Start with small dataset: python examples/mist_pipeline.py --num-episodes 5")
        print("  3. Use GUI for visualization: python examples/mist_pipeline.py --gui")
        print()
        
    except Exception as e:
        print(f"\n✗ Test failed with error: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
