#!/usr/bin/env python3
"""
Baseline Training for Multi-Drone Payload Transport

Simple direct policy learning without meta-learning for comparison with MIST.
- Trains a feedforward policy network on successful trajectories
- No explicit failure detection / context encoding
- Behavioral cloning approach
- Proper training dataset (50+ episodes, 50+ epochs)

Usage:
  python baseline_training.py --num-episodes 50 --num-epochs 50 --device cpu
"""

import os
import sys
import argparse
import numpy as np
from pathlib import Path

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Gym / environment
from gym_pybullet_drones.envs.MISTPayloadAviary import MISTPayloadAviary
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))


################################################################################
# BASELINE POLICY NETWORK
################################################################################

class BaselinePolicy(nn.Module):
    """Simple feedforward policy network for payload transport."""
    
    def __init__(self, obs_dim: int, action_dim: int, num_drones: int, hidden_dim: int = 128):
        """Initialize baseline policy.
        
        Parameters
        ----------
        obs_dim : int
            Observation dimension
        action_dim : int
            Action dimension per drone
        num_drones : int
            Number of drones
        hidden_dim : int
            Hidden layer dimension
        
        """
        super().__init__()
        
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.num_drones = num_drones
        
        # Policy network: obs -> actions
        self.policy = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_drones * action_dim)
        )
    
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Forward pass.
        
        Parameters
        ----------
        obs : torch.Tensor
            Observation tensor (batch, obs_dim)
        
        Returns
        -------
        torch.Tensor
            Action tensor (batch, num_drones, action_dim)
        
        """
        batch_size = obs.shape[0]
        actions = self.policy(obs)
        return actions.view(batch_size, self.num_drones, self.action_dim)


################################################################################
# DATA COLLECTION
################################################################################

def collect_baseline_data(num_drones: int, num_episodes: int, episode_length: int):
    """Collect trajectory data from environment.
    
    Parameters
    ----------
    num_drones : int
        Number of drones
    num_episodes : int
        Number of episodes to collect
    episode_length : int
        Length of each episode
    
    Returns
    -------
    tuple
        (obs_data, action_data) as numpy arrays
    
    """
    print("\n" + "="*80)
    print("  DATA COLLECTION: BASELINE POLICY")
    print("="*80)
    print(f"\nCollecting {num_episodes} episodes of {episode_length} steps each...")
    print(f"  - Num drones: {num_drones}")
    print(f"  - Episode length: {episode_length}")
    
    env = MISTPayloadAviary(
        num_drones=num_drones,
        physics=Physics.PYB,
        gui=False,
        obs=ObservationType.KIN,
        act=ActionType.RPM
    )
    
    all_obs = []
    all_actions = []
    
    for ep in range(num_episodes):
        obs, info = env.reset()
        
        # Random failure config for diversity (mostly nominal during collection)
        # Use mainly nominal (70%) and degraded (30%), avoid failed state during collection
        rand = np.random.random(num_drones)
        health_states = np.where(rand < 0.7, 0, 1)  # 0=nominal, 1=degraded (no failures)
        for i in range(num_drones):
            env.setAgentHealth(i, health_states[i])
        
        episode_obs = []
        episode_actions = []
        
        # Stabilization period: let drones settle at hover
        hover_rpm = 6500  # Crazyflie hover RPM (empirically tuned)
        for _ in range(50):
            action = np.array([
                [hover_rpm] * 4,
                [hover_rpm] * 4
            ])
            obs, _, _, _, _ = env.step(action)
        
        # Data collection phase
        for step in range(episode_length):
            # Stable hover control: constant RPM with small perturbations
            # Add small random actions for exploration
            base_rpm = hover_rpm
            noise = np.random.normal(0, 200, (num_drones, 4))  # Small noise
            
            action = np.array([
                np.clip(base_rpm + noise[0], 0, 8000),
                np.clip(base_rpm + noise[1], 0, 8000)
            ])
            
            # Only store core observation (first 12 dims per drone) for consistency
            core_obs = obs[:, :12] if obs.ndim == 2 and obs.shape[1] >= 12 else obs
            
            episode_obs.append(core_obs.copy())
            episode_actions.append(action.copy())
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            if terminated or truncated:
                break
        
        all_obs.extend(episode_obs)
        all_actions.extend(episode_actions)
        
        if (ep + 1) % 10 == 0:
            print(f"  [Episode {ep+1}/{num_episodes}] Collected {len(episode_obs)} steps")
    
    env.close()
    
    # Convert to numpy arrays
    obs_data = np.array(all_obs, dtype=np.float32)  # (total_steps, num_drones, 12)
    action_data = np.array(all_actions, dtype=np.float32)  # (total_steps, num_drones, 4)
    
    print(f"\n✓ Data collection complete")
    print(f"  - Total samples: {len(obs_data)}")
    print(f"  - Observation shape: {obs_data.shape}")
    print(f"  - Action shape: {action_data.shape}")
    
    return obs_data, action_data


################################################################################
# TRAINING
################################################################################

def train_baseline(obs_data: np.ndarray,
                   action_data: np.ndarray,
                   num_drones: int,
                   num_epochs: int = 50,
                   batch_size: int = 32,
                   learning_rate: float = 1e-3,
                   device: str = 'cpu'):
    """Train baseline policy network.
    
    Parameters
    ----------
    obs_data : np.ndarray
        Observation data (num_samples, num_drones, obs_dim)
    action_data : np.ndarray
        Action data (num_samples, num_drones, 4)
    num_drones : int
        Number of drones
    num_epochs : int
        Number of training epochs
    batch_size : int
        Batch size
    learning_rate : float
        Learning rate
    device : str
        'cpu' or 'cuda'
    
    Returns
    -------
    BaselinePolicy
        Trained policy network
    
    """
    print("\n" + "="*80)
    print("  BASELINE POLICY TRAINING")
    print("="*80)
    
    # Flatten observations and actions for policy
    num_samples = obs_data.shape[0]
    obs_dim = obs_data.shape[1] * obs_data.shape[2]  # num_drones * obs_per_drone
    action_dim = 4  # RPM per motor
    
    obs_flat = obs_data.reshape(num_samples, -1)  # (num_samples, num_drones*obs_dim)
    action_flat = action_data.reshape(num_samples, -1)  # (num_samples, num_drones*4)
    
    print(f"\nPreparing training dataset...")
    print(f"  - Num samples: {num_samples}")
    print(f"  - Observation dimension: {obs_dim}")
    print(f"  - Action dimension: {num_drones * action_dim}")
    
    # Convert to tensors
    obs_tensor = torch.from_numpy(obs_flat).to(device)
    action_tensor = torch.from_numpy(action_flat).to(device)
    
    # Create dataloader
    dataset = TensorDataset(obs_tensor, action_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    # Create policy network
    policy = BaselinePolicy(
        obs_dim=obs_dim,
        action_dim=action_dim,
        num_drones=num_drones,
        hidden_dim=128
    ).to(device)
    
    # Optimizer and loss
    optimizer = optim.Adam(policy.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    
    print(f"\nTraining configuration:")
    print(f"  - Epochs: {num_epochs}")
    print(f"  - Batch size: {batch_size}")
    print(f"  - Learning rate: {learning_rate}")
    print(f"  - Device: {device}")
    
    # Training loop
    policy.train()
    best_loss = float('inf')
    
    for epoch in range(num_epochs):
        total_loss = 0
        num_batches = 0
        
        for obs_batch, action_batch in dataloader:
            # Forward pass
            pred_actions = policy(obs_batch)
            pred_actions_flat = pred_actions.view(pred_actions.shape[0], -1)
            
            loss = criterion(pred_actions_flat, action_batch)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches
        
        if avg_loss < best_loss:
            best_loss = avg_loss
        
        if (epoch + 1) % 10 == 0:
            print(f"[Epoch {epoch+1:3d}/{num_epochs}] Loss: {avg_loss:.6f}")
    
    print(f"\n✓ Training complete")
    print(f"  - Final loss: {avg_loss:.6f}")
    print(f"  - Best loss: {best_loss:.6f}")
    
    return policy


################################################################################
# TESTING
################################################################################

def test_baseline(policy: BaselinePolicy,
                  num_drones: int,
                  episode_length: int = 500,
                  num_tests: int = 7):
    """Test baseline policy on failure scenarios.
    
    Parameters
    ----------
    policy : BaselinePolicy
        Trained policy network
    num_drones : int
        Number of drones
    episode_length : int
        Length of test episode
    num_tests : int
        Number of failure scenarios to test
    
    Returns
    -------
    dict
        Results dictionary
    
    """
    print("\n" + "="*80)
    print("  BASELINE POLICY TESTING")
    print("="*80)
    
    # Define failure scenarios
    failure_configs = [
        [0, 0],  # Both nominal
        [1, 0],  # Degraded, nominal
        [0, 1],  # Nominal, degraded
        [1, 1],  # Both degraded
        [2, 0],  # Failed, nominal
        [0, 2],  # Nominal, failed
        [2, 1],  # Failed, degraded
    ]
    
    policy.eval()
    device = next(policy.parameters()).device
    
    results = {}
    
    with torch.no_grad():
        for config_idx, config in enumerate(failure_configs):
            print(f"\nTesting failure config: {config}")
            
            env = MISTPayloadAviary(
                num_drones=num_drones,
                physics=Physics.PYB,
                gui=False,
                obs=ObservationType.KIN,
                act=ActionType.RPM
            )
            
            obs, info = env.reset()
            
            # Set health states
            for i, health in enumerate(config):
                env.setAgentHealth(i, health)
            
            total_reward = 0
            max_drift = 0
            velocities = []
            
            for step in range(episode_length):
                # Extract core observation (first 12 dims per drone)
                core_obs = obs[:, :12] if obs.ndim == 2 and obs.shape[1] >= 12 else obs
                
                # Get policy action
                obs_flat = torch.from_numpy(core_obs.reshape(1, -1)).float().to(device)
                action_tensor = policy(obs_flat)
                action = action_tensor.cpu().numpy()[0]
                
                obs, reward, terminated, truncated, info = env.step(action)
                
                total_reward += reward
                
                # Track payload drift
                if hasattr(env, 'payload_id') and env.payload_id is not None:
                    import pybullet as p
                    payload_pos, _ = p.getBasePositionAndOrientation(
                        env.payload_id,
                        physicsClientId=env.CLIENT
                    )
                    drift = np.linalg.norm(payload_pos[:2] - np.array([0, 0]))
                    max_drift = max(max_drift, drift)
                    
                    _, vel = p.getBaseVelocity(env.payload_id, physicsClientId=env.CLIENT)
                    velocities.append(np.linalg.norm(vel))
                
                if step % 100 == 0:
                    print(f"  Step {step+1}/{episode_length}")
                
                if terminated or truncated:
                    break
            
            avg_velocity = np.mean(velocities) if velocities else 0
            
            # Convert numpy scalars to Python float
            total_reward_scalar = float(total_reward) if np.isscalar(total_reward) else float(np.sum(total_reward))
            
            results[f"config_{config[0]}_{config[1]}"] = {
                'health_config': config,
                'avg_reward': float(total_reward_scalar / max(1, episode_length)),
                'max_drift': float(max_drift),
                'avg_velocity': float(avg_velocity)
            }
            
            print(f"  Avg Reward: {results[f'config_{config[0]}_{config[1]}']['avg_reward']:.4f}")
            print(f"  Max Drift: {results[f'config_{config[0]}_{config[1]}']['max_drift']:.4f} m")
            print(f"  Avg Velocity: {results[f'config_{config[0]}_{config[1]}']['avg_velocity']:.4f} m/s")
            
            env.close()
    
    return results


################################################################################
# MAIN
################################################################################

def main():
    """Main pipeline."""
    parser = argparse.ArgumentParser(description='Baseline training for payload transport')
    parser.add_argument('--num-drones', type=int, default=2, help='Number of drones')
    parser.add_argument('--num-episodes', type=int, default=1000, help='Number of episodes (recommend 1000+)')
    parser.add_argument('--episode-length', type=int, default=500, help='Episode length')
    parser.add_argument('--num-epochs', type=int, default=100, help='Training epochs (recommend 100+)')
    parser.add_argument('--batch-size', type=int, default=32, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--device', type=str, default='cpu', help='Device (cpu/cuda)')
    parser.add_argument('--save-path', type=str, default='baseline_model.pt', help='Model save path')
    args = parser.parse_args()
    
    print("\n" + "="*80)
    print("  BASELINE TRAINING FOR MULTI-DRONE PAYLOAD TRANSPORT")
    print("="*80)
    
    # Phase 1: Data Collection
    obs_data, action_data = collect_baseline_data(
        num_drones=args.num_drones,
        num_episodes=args.num_episodes,
        episode_length=args.episode_length
    )
    
    # Phase 2: Training
    policy = train_baseline(
        obs_data=obs_data,
        action_data=action_data,
        num_drones=args.num_drones,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        device=args.device
    )
    
    # Save model
    os.makedirs('baseline_checkpoints', exist_ok=True)
    save_path = f"baseline_checkpoints/{args.save_path}"
    torch.save(policy.state_dict(), save_path)
    print(f"\n✓ Model saved to: {save_path}")
    
    # Phase 3: Testing
    results = test_baseline(
        policy=policy,
        num_drones=args.num_drones,
        episode_length=args.episode_length
    )
    
    # Phase 4: Analysis
    print("\n" + "="*80)
    print("  BASELINE RESULTS SUMMARY")
    print("="*80)
    print("\nFailure Config       | Avg Reward   | Max Drift (m) | Avg Velocity (m/s)")
    print("-" * 75)
    
    rewards = []
    drifts = []
    velocities = []
    
    for key, res in sorted(results.items()):
        config = res['health_config']
        reward = res['avg_reward']
        drift = res['max_drift']
        velocity = res['avg_velocity']
        
        print(f"config_{config[0]}_{config[1]:20} | {reward:12.4f} | {drift:13.4f} | {velocity:18.4f}")
        
        rewards.append(reward)
        drifts.append(drift)
        velocities.append(velocity)
    
    print("-" * 75)
    print(f"{'Mean':20} | {np.mean(rewards):12.4f} | {np.mean(drifts):13.4f} | {np.mean(velocities):18.4f}")
    print(f"{'Std Dev':20} | {np.std(rewards):12.4f} | {np.std(drifts):13.4f} | {np.std(velocities):18.4f}")
    
    print("\n" + "="*80)
    print("  BASELINE TRAINING COMPLETE")
    print("="*80)
    print("\nNext: Compare with MIST results")
    print(f"  mist_results_dir: results/")
    print(f"  baseline_results_dir: baseline_checkpoints/")


if __name__ == '__main__':
    main()
