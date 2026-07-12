"""Meta-learning training pipeline for MIST framework.

Trains context encoder to infer agent health states and adapts policies
to handle multi-drone payload transport under failures.
"""

import numpy as np
import pybullet as p
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Tuple, Dict, List

# Optional import for wandb logging
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

from gym_pybullet_drones.control.ContextEncoder import ContextEncoder, ContextDecoderLoss
from gym_pybullet_drones.control.ForceAllocator import ContextConditionedForceAllocator, ForceAllocationSolver


class MISTMetaLearner:
    """Meta-learning framework for cooperative payload transport under failures."""
    
    def __init__(self,
                 num_drones: int = 2,
                 obs_dim: int = None,
                 action_dim: int = 4,
                 latent_dim: int = 32,
                 payload_mass: float = 0.02,
                 learning_rate: float = 1e-3,
                 device: str = 'cpu',
                 use_wandb: bool = False):
        """Initialize meta-learner.
        
        Parameters
        ----------
        num_drones : int
            Number of drones
        obs_dim : int or None
            Observation dimension. If None, defaults to num_drones*12 (flattened kinematic obs)
        action_dim : int
            Action dimension per drone
        latent_dim : int
            Latent context dimension
        learning_rate : float
            Learning rate for optimizer
        device : str
            'cpu' or 'cuda'
        use_wandb : bool
            Whether to log to Weights & Biases
        
        """
        self.num_drones = num_drones
        # Default obs_dim to flattened kinematic observations (num_drones * 12)
        if obs_dim is None:
            self.obs_dim = num_drones * 12
        else:
            self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.payload_mass = payload_mass
        self.device = device
        self.use_wandb = use_wandb
        
        # Initialize context encoder
        self.context_encoder = ContextEncoder(
            obs_dim=self.obs_dim,
            action_dim=action_dim,
            latent_dim=latent_dim,
            num_drones=num_drones
        ).to(device)
        
        # Initialize force allocator
        self.force_solver = ForceAllocationSolver(
            num_drones=num_drones,
            max_force_per_drone=0.55
        )
        self.force_allocator = ContextConditionedForceAllocator(self.force_solver)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(self.context_encoder.parameters(), lr=learning_rate)
        self.criterion = ContextDecoderLoss(alpha=1.0, beta=1.0)
        self.training_history: List[Dict[str, float]] = []
        
        # Logging
        if use_wandb and WANDB_AVAILABLE:
            wandb.init(project="mist-payload-transport", name="meta-learning")
        elif use_wandb and not WANDB_AVAILABLE:
            print("[WARNING] wandb requested but not installed. Install with: pip install wandb")

    ################################################################################

    def collect_task_data(self,
                         num_episodes: int = 10,
                         episode_length: int = 500,
                         gui: bool = False
                         ) -> List[Dict[str, np.ndarray]]:
        """Collect training data by running episodes with different failure scenarios.
        
        Parameters
        ----------
        num_episodes : int
            Number of episodes to collect
        episode_length : int
            Number of steps per episode
        gui : bool
            Whether to show PyBullet GUI
            
        Returns
        -------
        list
            Per-episode trajectory records and metadata
        
        """
        # Import here to avoid circular imports
        from gym_pybullet_drones.envs.MISTPayloadAviary import MISTPayloadAviary
        
        episodes = []
        failure_injection_step = max(1, episode_length // 2)
        
        for episode in range(num_episodes):
            # Cycle through failure configurations to guarantee coverage.
            failure_catalog = self._enumerate_failure_configs()
            failure_config = failure_catalog[episode % len(failure_catalog)].copy()
            
            print(f"\n[Episode {episode+1}/{num_episodes}] Health config: {failure_config}")
            
            # Run environment with this failure config
            env = MISTPayloadAviary(
                num_drones=self.num_drones,
                gui=gui,
                record=False,
                payload_mass=self.payload_mass
            )
            
            obs, info = env.reset()
            
            # Set agent health states
            for drone_id, health_state in enumerate(failure_config):
                env.setAgentHealth(drone_id, health_state)
            
            # Episode data
            episode_data = {
                'obs': [],
                'actions': [],
                'residuals': [],
                'health_states': [],
                'effectiveness': [],
                'rewards': [],
                'dones': []
            }
            
            # Stabilization period: let drones settle at hover
            hover_action = np.zeros((self.num_drones, self.action_dim), dtype=np.float32)
            for _ in range(50):
                action = hover_action
                obs, _, _, _, _ = env.step(action)

            hover_rpm = float(env.HOVER_RPM)
            max_rpm = float(env.MAX_RPM)
            target_pos = env.target_payload_pos.copy()
            target_pos[:2] += np.random.uniform(-0.05, 0.05, size=2).astype(np.float32)
            
            # Run episode
            for step in range(episode_length):
                if step == failure_injection_step:
                    for drone_id, health_state in enumerate(failure_config):
                        env.setAgentHealth(drone_id, int(health_state))

                desired_wrench = self._compute_desired_wrench(env, target_pos)
                grasp_matrix = env._computeGraspMatrix()
                rpm_cmd, _ = self.force_allocator.allocate(
                    grasp_matrix=grasp_matrix,
                    desired_wrench=desired_wrench,
                    health_states=env.health_states.copy(),
                    effectiveness=env.effectiveness.copy(),
                )
                action = self._rpm_to_action(rpm_cmd, hover_rpm, max_rpm)
                
                obs, reward, terminated, truncated, info = env.step(action)
                
                # Get trajectory history and residuals
                obs_hist, action_hist, residual_hist = env.getTrajectoryHistory()
                
                episode_data['obs'].append(obs_hist)
                episode_data['actions'].append(action_hist)
                episode_data['residuals'].append(residual_hist)
                episode_data['health_states'].append(env.health_states.copy())
                episode_data['effectiveness'].append(env.effectiveness.copy())
                episode_data['rewards'].append(np.asarray(reward, dtype=np.float32))
                episode_data['dones'].append(terminated or truncated)
                
                if terminated or truncated:
                    break
            
            env.close()
            
            # Store episode
            episodes.append(episode_data)
        
        return episodes

    ################################################################################

    def _sample_failure_config(self) -> np.ndarray:
        """Sample a random failure configuration.
        
        Returns
        -------
        np.ndarray
            (num_drones,) health state per drone
        
        """
        # Probabilities for each health state
        health_probs = [0.7, 0.2, 0.1]  # [nominal, degraded, failed]
        
        config = np.array([
            np.random.choice([0, 1, 2], p=health_probs)
            for _ in range(self.num_drones)
        ])
        
        return config

    ################################################################################

    def _enumerate_failure_configs(self) -> List[np.ndarray]:
        """Enumerate all discrete health-state combinations."""
        configs = []
        for states in np.ndindex(*(3 for _ in range(self.num_drones))):
            configs.append(np.array(states, dtype=int))
        return configs

    ################################################################################

    def train_encoder(self,
                     trajectories: List[Dict[str, np.ndarray]],
                     num_epochs: int = 100,
                     batch_size: int = 32):
        """Train context encoder using collected trajectories.
        
        Parameters
        ----------
        trajectories : list
            Collected trajectories from collect_task_data
        num_epochs : int
            Number of training epochs
        batch_size : int
            Batch size for training
        
        """
        print(f"\n[Training] Preparing dataset from {len(trajectories)} episodes...")
        
        # Prepare dataset
        obs_data = []
        action_data = []
        residual_data = []
        health_data = []
        effectiveness_data = []
        
        for episode_data in trajectories:
            obs_list = episode_data['obs']
            action_list = episode_data['actions']
            residual_list = episode_data['residuals']
            health_states = np.array(episode_data['health_states'])
            effectiveness = np.array(episode_data['effectiveness'])
            
            # Convert lists to arrays
            obs_array = np.array(obs_list)  # (episode_length, history_size, obs_dim)
            action_array = np.array(action_list)  # (episode_length, history_size, num_drones, action_dim)
            residual_array = np.array(residual_list)  # (episode_length, history_size, 6)
            
            # Flatten episode dimension
            if len(obs_list) == 0:
                continue
            
            obs_data.append(obs_array)
            action_data.append(action_array)
            residual_data.append(residual_array)
            health_data.extend(list(health_states))
            effectiveness_data.extend(list(effectiveness))
        
        if not obs_data:
            raise ValueError("No trajectory samples were collected for encoder training")
        
        # Concatenate all episodes
        obs_tensor = torch.FloatTensor(np.vstack(obs_data))
        action_tensor = torch.FloatTensor(np.vstack(action_data))
        residual_tensor = torch.FloatTensor(np.vstack(residual_data))
        health_tensor = torch.LongTensor(np.array(health_data))
        effectiveness_tensor = torch.FloatTensor(np.array(effectiveness_data))
        
        print(f"[Training] Dataset size: {obs_tensor.shape[0]} samples")
        
        # Create data loader
        dataset = TensorDataset(
            obs_tensor,
            action_tensor,
            residual_tensor,
            health_tensor,
            effectiveness_tensor
        )
        dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
        
        # Training loop
        self.context_encoder.train()
        self.training_history = []
        
        for epoch in range(num_epochs):
            total_loss = 0
            total_health_loss = 0
            total_effectiveness_loss = 0
            total_health_correct = 0
            total_health_count = 0
            total_effectiveness_mae = 0
            num_batches = 0
            
            for obs_batch, action_batch, residual_batch, health_batch, effectiveness_batch in dataloader:
                obs_batch = obs_batch.to(self.device)
                action_batch = action_batch.to(self.device)
                residual_batch = residual_batch.to(self.device)
                health_batch = health_batch.to(self.device)
                effectiveness_batch = effectiveness_batch.to(self.device)
                
                # Forward pass
                latent, health_logits, effectiveness, predicted_residual = self.context_encoder(
                    obs_batch, action_batch, residual_batch
                )

                # Full loss via criterion: residual prediction + health cls + latent L2 reg
                target_residual = residual_batch[:, -1, :]
                loss = self.criterion(
                    predicted_residual, target_residual, health_logits, health_batch, latent
                )
                effectiveness_loss = torch.nn.functional.mse_loss(effectiveness, effectiveness_batch)
                loss = loss + effectiveness_loss

                # Component metrics recomputed for logging only
                batch_size = obs_batch.shape[0]
                health_logits_flat = health_logits.view(batch_size * self.num_drones, -1)
                health_batch_flat = health_batch.view(batch_size * self.num_drones)
                health_loss = torch.nn.functional.cross_entropy(health_logits_flat, health_batch_flat)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                total_loss += loss.item()
                total_health_loss += health_loss.item()
                total_effectiveness_loss += effectiveness_loss.item()
                predicted_health = torch.argmax(health_logits, dim=-1)
                total_health_correct += int((predicted_health == health_batch).sum().item())
                total_health_count += int(health_batch.numel())
                total_effectiveness_mae += float(torch.mean(torch.abs(effectiveness - effectiveness_batch)).item())
                num_batches += 1
            
            avg_loss = total_loss / num_batches
            avg_health_loss = total_health_loss / num_batches
            avg_effectiveness_loss = total_effectiveness_loss / num_batches
            avg_health_accuracy = total_health_correct / max(1, total_health_count)
            avg_effectiveness_mae = total_effectiveness_mae / num_batches
            self.training_history.append(
                {
                    'epoch': epoch + 1,
                    'loss': float(avg_loss),
                    'health_loss': float(avg_health_loss),
                    'effectiveness_loss': float(avg_effectiveness_loss),
                    'health_accuracy': float(avg_health_accuracy),
                    'effectiveness_mae': float(avg_effectiveness_mae),
                }
            )
            
            if (epoch + 1) % 5 == 0 or epoch == 0 or epoch + 1 == num_epochs:
                print(
                    f"[Epoch {epoch+1}/{num_epochs}] "
                    f"loss={avg_loss:.4f} "
                    f"health_acc={avg_health_accuracy:.3f} "
                    f"eff_mae={avg_effectiveness_mae:.3f}"
                )
            
            if self.use_wandb and WANDB_AVAILABLE:
                wandb.log(
                    {
                        'train_loss': avg_loss,
                        'health_loss': avg_health_loss,
                        'effectiveness_loss': avg_effectiveness_loss,
                        'train_health_accuracy': avg_health_accuracy,
                        'train_effectiveness_mae': avg_effectiveness_mae,
                        'epoch': epoch,
                    }
                )

        return list(self.training_history)

    ################################################################################

    def _rpm_to_action(self, rpm: np.ndarray, hover_rpm: float, max_rpm: float) -> np.ndarray:
        """Convert raw RPM commands into the normalized RPM action space."""
        rpm = np.asarray(rpm, dtype=np.float32)
        action = np.empty_like(rpm, dtype=np.float32)
        lower_mask = rpm <= hover_rpm
        action[lower_mask] = rpm[lower_mask] / max(1e-6, hover_rpm) - 1.0
        action[~lower_mask] = (rpm[~lower_mask] - hover_rpm) / max(1e-6, max_rpm - hover_rpm)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    ################################################################################

    def _compute_desired_wrench(self,
                                env,
                                target_pos: np.ndarray
                                ) -> np.ndarray:
        """Compute a simple PD payload wrench for hover/position hold."""
        payload_pos, payload_quat = p.getBasePositionAndOrientation(
            env.payload_id,
            physicsClientId=env.CLIENT
        )
        payload_vel, payload_ang_vel = p.getBaseVelocity(
            env.payload_id,
            physicsClientId=env.CLIENT
        )
        payload_rpy = np.array(p.getEulerFromQuaternion(payload_quat), dtype=np.float32)

        payload_pos = np.array(payload_pos, dtype=np.float32)
        payload_vel = np.array(payload_vel, dtype=np.float32)
        payload_ang_vel = np.array(payload_ang_vel, dtype=np.float32)

        pos_error = target_pos - payload_pos
        vel_error = -payload_vel

        force_cmd = (
            env.payload_mass * env.GRAVITY * np.array([0.0, 0.0, 1.0], dtype=np.float32)
            + 4.0 * pos_error
            + 1.5 * vel_error
        )
        torque_cmd = -0.15 * payload_rpy - 0.05 * payload_ang_vel

        return np.concatenate([force_cmd, torque_cmd]).astype(np.float32)

    ################################################################################

    def test_adaptation(self,
                       failure_config: np.ndarray,
                       num_steps: int = 500,
                       failure_injection_step: int | None = None,
                       seed: int | None = None,
                       gui: bool = True) -> Dict:
        """Test meta-learning adaptation on a specific failure configuration.
        
        Parameters
        ----------
        failure_config : np.ndarray
            (num_drones,) health state configuration
        num_steps : int
            Number of steps to run
        failure_injection_step : int | None
            If provided, start nominal and inject the failure at this step
        seed : int | None
            Optional environment reset seed for reproducible evaluation
        gui : bool
            Show visualization
            
        Returns
        -------
        dict
            Test metrics and results
        
        """
        # Import here to avoid circular imports
        from gym_pybullet_drones.envs.MISTPayloadAviary import MISTPayloadAviary
        
        print(f"\n[Testing] Failure config: {failure_config}")
        
        env = MISTPayloadAviary(
            num_drones=self.num_drones,
            gui=gui,
            payload_mass=self.payload_mass
        )
        
        obs, info = env.reset(seed=seed)
        
        if failure_injection_step is None:
            for drone_id, health_state in enumerate(failure_config):
                env.setAgentHealth(drone_id, health_state)
        
        # Test metrics
        metrics = {
            'payload_position': [],
            'payload_velocity': [],
            'payload_stability': [],
            'rewards': [],
            'inferred_health': [],
            'effectiveness': [],
            'rpm_commands': [],
            'health_accuracy': [],
            'effectiveness_error': []
        }
        
        self.context_encoder.eval()
        
        # Stabilization period
        hover_rpm = float(env.HOVER_RPM)
        max_rpm = float(env.MAX_RPM)
        hover_action = np.zeros((self.num_drones, self.action_dim), dtype=np.float32)
        for _ in range(50):
            action = hover_action
            obs, _, _, _, _ = env.step(action)
        
        target_pos = env.target_payload_pos.copy()
        
        # Test episode
        for step in range(num_steps):
            if failure_injection_step is not None and step == failure_injection_step:
                for drone_id, health_state in enumerate(failure_config):
                    env.setAgentHealth(drone_id, health_state)

            # Get trajectory history
            obs_hist, action_hist, residual_hist = env.getTrajectoryHistory()
            
            # Infer health states
            health_inferred, effectiveness = self.context_encoder.infer_health_state(
                obs_hist, action_hist, residual_hist
            )
            
            metrics['inferred_health'].append(health_inferred)
            metrics['effectiveness'].append(effectiveness)
            metrics['health_accuracy'].append(
                float(np.mean(health_inferred == env.health_states))
            )
            metrics['effectiveness_error'].append(
                float(np.mean(np.abs(effectiveness - env.effectiveness)))
            )
            
            desired_wrench = self._compute_desired_wrench(env, target_pos)
            grasp_matrix = env._computeGraspMatrix()
            rpm_cmd, allocation_info = self.force_allocator.allocate(
                grasp_matrix=grasp_matrix,
                desired_wrench=desired_wrench,
                health_states=health_inferred,
                effectiveness=effectiveness
            )
            action = self._rpm_to_action(rpm_cmd, hover_rpm, max_rpm)
            
            obs, reward, terminated, truncated, info = env.step(action)
            
            payload_pos, payload_quat = p.getBasePositionAndOrientation(
                env.payload_id,
                physicsClientId=env.CLIENT
            )
            payload_vel, payload_ang_vel = p.getBaseVelocity(
                env.payload_id,
                physicsClientId=env.CLIENT
            )
            payload_pos = np.asarray(payload_pos, dtype=np.float32)
            payload_vel = np.asarray(payload_vel, dtype=np.float32)
            payload_ang_vel = np.asarray(payload_ang_vel, dtype=np.float32)
            
            metrics['payload_position'].append(payload_pos)
            metrics['payload_velocity'].append(payload_vel)
            metrics['payload_stability'].append(float(np.linalg.norm(payload_ang_vel)))
            metrics['rewards'].append(np.asarray(reward, dtype=np.float32))
            metrics['rpm_commands'].append(allocation_info['force_magnitudes'])
            
            if (step + 1) % 100 == 0:
                print(f"  Step {step+1}/{num_steps}")
            
            if terminated or truncated:
                break
        
        env.close()
        
        # Compute summary metrics
        target_pos = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        payload_errors = [
            float(np.linalg.norm(np.asarray(pos, dtype=np.float32) - target_pos))
            for pos in metrics['payload_position']
        ]

        summary = {
            'num_steps': len(metrics['rewards']),
            'avg_reward': float(np.mean(np.asarray(metrics['rewards']))),
            'payload_drift': float(np.mean(payload_errors)) if payload_errors else 0.0,
            'avg_velocity': float(np.mean(
                [np.linalg.norm(v) for v in metrics['payload_velocity']]
            )) if metrics['payload_velocity'] else 0.0,
            'avg_force_magnitude': float(np.mean(np.asarray(metrics['rpm_commands']))) if metrics['rpm_commands'] else 0.0,
            'health_accuracy': float(np.mean(metrics['health_accuracy'])) if metrics['health_accuracy'] else 0.0,
            'effectiveness_mae': float(np.mean(metrics['effectiveness_error'])) if metrics['effectiveness_error'] else 0.0
        }
        
        print(f"  Avg Reward: {summary['avg_reward']:.3f}")
        print(f"  Payload Drift: {summary['payload_drift']:.3f} m")
        print(f"  Avg Velocity: {summary['avg_velocity']:.3f} m/s")
        
        return summary

    ################################################################################

    def save_checkpoint(self, path: str):
        """Save model checkpoint.
        
        Parameters
        ----------
        path : str
            Path to save checkpoint
        
        """
        torch.save({
            'encoder_state': self.context_encoder.state_dict(),
            'optimizer_state': self.optimizer.state_dict()
        }, path)
        print(f"[Saved] Checkpoint to {path}")

    ################################################################################

    def load_checkpoint(self, path: str):
        """Load model checkpoint.
        
        Parameters
        ----------
        path : str
            Path to load checkpoint
        
        """
        checkpoint = torch.load(path, map_location=self.device)
        self.context_encoder.load_state_dict(checkpoint['encoder_state'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state'])
        print(f"[Loaded] Checkpoint from {path}")
