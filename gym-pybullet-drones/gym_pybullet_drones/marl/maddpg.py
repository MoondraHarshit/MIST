"""Lightweight parameter-shared MADDPG baseline for cooperative payload transport."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from gym_pybullet_drones.marl.payload_env import CooperativePayloadEnv


def mlp(input_dim: int, hidden_dim: int, output_dim: int, squash: bool = False) -> nn.Sequential:
    """Build a simple MLP."""
    layers: List[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.ReLU(),
        nn.Linear(hidden_dim, output_dim),
    ]
    if squash:
        layers.append(nn.Tanh())
    return nn.Sequential(*layers)


class ReplayBuffer:
    """Simple replay buffer for centralized-critic transitions."""

    def __init__(self, capacity: int):
        self.buffer: Deque[Tuple[np.ndarray, ...]] = deque(maxlen=capacity)

    def add(self, *transition):
        self.buffer.append(tuple(transition))

    def sample(self, batch_size: int):
        idx = np.random.choice(len(self.buffer), size=batch_size, replace=False)
        batch = [self.buffer[i] for i in idx]
        return tuple(np.asarray(items) for items in zip(*batch))

    def __len__(self):
        return len(self.buffer)


@dataclass
class MADDPGConfig:
    """Training hyperparameters for MADDPG."""

    total_timesteps: int = 20_000
    batch_size: int = 128
    replay_size: int = 100_000
    warmup_steps: int = 1_000
    gamma: float = 0.99
    tau: float = 0.005
    actor_lr: float = 3e-4
    critic_lr: float = 3e-4
    hidden_dim: int = 128
    exploration_noise: float = 0.1
    policy_delay: int = 2
    max_grad_norm: float = 0.5
    device: str = "cpu"
    log_interval_steps: int = 512  # log metrics every N env steps


class MADDPGTrainer:
    """Minimal shared-actor MADDPG trainer for homogeneous agents."""

    def __init__(self, env: CooperativePayloadEnv, config: MADDPGConfig):
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.training_history: List[dict] = []

        self.actor = mlp(env.obs_dim, config.hidden_dim, env.action_dim, squash=True).to(self.device)
        self.actor_target = mlp(env.obs_dim, config.hidden_dim, env.action_dim, squash=True).to(self.device)
        critic_input_dim = env.state_dim + env.num_agents * env.action_dim
        self.critic = mlp(critic_input_dim, config.hidden_dim, 1).to(self.device)
        self.critic_target = mlp(critic_input_dim, config.hidden_dim, 1).to(self.device)

        self.actor_target.load_state_dict(self.actor.state_dict())
        self.critic_target.load_state_dict(self.critic.state_dict())

        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.actor_lr)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.critic_lr)
        self.replay = ReplayBuffer(config.replay_size)

    def train(self, seed: int = 0) -> List[dict]:
        """Run MADDPG training and return episode summaries."""
        import time
        torch.manual_seed(seed)
        np.random.seed(seed)

        obs, state, _ = self.env.reset(seed=seed)
        episode_reward = 0.0
        episode_length = 0
        summaries: List[dict] = []
        self.training_history = []

        critic_loss_accum: List[float] = []
        actor_loss_accum: List[float] = []
        recent_ep_rewards: List[float] = []
        train_start = time.time()

        for step in range(self.config.total_timesteps):
            if step < self.config.warmup_steps:
                action = np.random.uniform(-1.0, 1.0, size=(self.env.num_agents, self.env.action_dim)).astype(np.float32)
            else:
                action = self._act(obs, noise_scale=self.config.exploration_noise)

            next_obs, reward, done, info = self.env.step(action)
            next_state = info["state"]
            team_reward = float(np.mean(reward))
            self.replay.add(state, obs, action, team_reward, next_state, next_obs, float(done))

            episode_reward += team_reward
            episode_length += 1
            obs, state = next_obs, next_state

            if len(self.replay) >= self.config.batch_size and step >= self.config.warmup_steps:
                m = self._update(step)
                critic_loss_accum.append(m["critic_loss"])
                if m["actor_loss"] is not None:
                    actor_loss_accum.append(m["actor_loss"])

            if done:
                summaries.append(
                    {
                        "episode_reward": episode_reward,
                        "episode_length": episode_length,
                        **info["payload_metrics"],
                    }
                )
                recent_ep_rewards.append(episode_reward)
                if self.env.config.failure_injection_step is not None:
                    self.env.schedule_failure(self.env.sample_failure_config())
                obs, state, _ = self.env.reset()
                episode_reward = 0.0
                episode_length = 0

            if (step + 1) % self.config.log_interval_steps == 0 or step == self.config.total_timesteps - 1:
                elapsed = max(1e-6, time.time() - train_start)
                record = {
                    "update": len(self.training_history) + 1,
                    "env_steps": step + 1,
                    "episodes_completed": len(summaries),
                    "recent_episode_reward_mean": float(np.mean(recent_ep_rewards)) if recent_ep_rewards else None,
                    "carry_episode_reward": float(episode_reward),
                    "sps": float((step + 1) / elapsed),
                    "critic_loss": float(np.mean(critic_loss_accum)) if critic_loss_accum else None,
                    "actor_loss": float(np.mean(actor_loss_accum)) if actor_loss_accum else None,
                }
                self.training_history.append(record)
                critic_loss_accum.clear()
                actor_loss_accum.clear()
                recent_ep_rewards.clear()

                idx = record["update"]
                if idx == 1 or idx % 10 == 0 or step == self.config.total_timesteps - 1:
                    r_text = f"{record['recent_episode_reward_mean']:.3f}" if record["recent_episode_reward_mean"] is not None else "n/a"
                    cl = f"{record['critic_loss']:.4f}" if record["critic_loss"] is not None else "n/a"
                    print(
                        f"[MADDPG] step={step+1}/{self.config.total_timesteps} "
                        f"episodes={len(summaries)} recent_reward={r_text} "
                        f"critic_loss={cl} sps={record['sps']:.1f}",
                        flush=True,
                    )

        return summaries

    def _act(self, obs: np.ndarray, noise_scale: float) -> np.ndarray:
        obs_tensor = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            action = self.actor(obs_tensor).cpu().numpy()
        if noise_scale > 0:
            action = action + np.random.normal(0.0, noise_scale, size=action.shape)
        return np.clip(action, -1.0, 1.0).astype(np.float32)

    def _update(self, step: int) -> dict:
        state, obs, action, reward, next_state, next_obs, done = self.replay.sample(self.config.batch_size)

        state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device)
        obs_t = torch.as_tensor(obs, dtype=torch.float32, device=self.device)
        action_t = torch.as_tensor(action, dtype=torch.float32, device=self.device)
        reward_t = torch.as_tensor(reward, dtype=torch.float32, device=self.device)
        next_state_t = torch.as_tensor(next_state, dtype=torch.float32, device=self.device)
        next_obs_t = torch.as_tensor(next_obs, dtype=torch.float32, device=self.device)
        done_t = torch.as_tensor(done, dtype=torch.float32, device=self.device)

        joint_action_t = action_t.reshape(self.config.batch_size, -1)
        with torch.no_grad():
            next_action = self.actor_target(next_obs_t.reshape(-1, self.env.obs_dim))
            next_action = next_action.reshape(self.config.batch_size, self.env.num_agents, self.env.action_dim)
            next_joint_action = next_action.reshape(self.config.batch_size, -1)
            target_q = self.critic_target(torch.cat([next_state_t, next_joint_action], dim=-1)).squeeze(-1)
            target = reward_t + self.config.gamma * (1.0 - done_t) * target_q

        current_q = self.critic(torch.cat([state_t, joint_action_t], dim=-1)).squeeze(-1)
        critic_loss = nn.functional.mse_loss(current_q, target)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
        self.critic_optimizer.step()

        actor_loss_val: Optional[float] = None
        if step % self.config.policy_delay == 0:
            policy_action = self.actor(obs_t.reshape(-1, self.env.obs_dim))
            policy_action = policy_action.reshape(self.config.batch_size, self.env.num_agents, self.env.action_dim)
            policy_joint_action = policy_action.reshape(self.config.batch_size, -1)
            actor_loss = -self.critic(torch.cat([state_t, policy_joint_action], dim=-1)).mean()

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
            self.actor_optimizer.step()

            self._soft_update(self.actor_target, self.actor)
            self._soft_update(self.critic_target, self.critic)
            actor_loss_val = float(actor_loss.item())

        return {"critic_loss": float(critic_loss.item()), "actor_loss": actor_loss_val}

    def _soft_update(self, target: nn.Module, source: nn.Module):
        for target_param, param in zip(target.parameters(), source.parameters()):
            target_param.data.copy_(
                (1.0 - self.config.tau) * target_param.data + self.config.tau * param.data
            )

    def evaluate(
        self,
        num_episodes: int = 1,
        failure_config: Optional[np.ndarray] = None,
        failure_step: Optional[int] = None,
        seed: int = 0,
    ) -> List[dict]:
        """Run deterministic evaluation episodes."""
        summaries: List[dict] = []

        original_step = self.env.config.failure_injection_step
        self.env.config.failure_injection_step = failure_step

        try:
            for episode_idx in range(num_episodes):
                if failure_step is not None and failure_config is not None:
                    self.env.schedule_failure(np.asarray(failure_config, dtype=int))
                obs, _, _ = self.env.reset(seed=seed + episode_idx)
                done = False
                episode_reward = 0.0
                episode_length = 0
                last_info = None

                while not done:
                    action = self._act(obs, noise_scale=0.0)
                    obs, reward, done, info = self.env.step(action)
                    episode_reward += float(np.mean(reward))
                    episode_length += 1
                    last_info = info

                summaries.append(
                    {
                        "episode_reward": episode_reward,
                        "episode_length": episode_length,
                        **last_info["payload_metrics"],
                    }
                )
        finally:
            self.env.config.failure_injection_step = original_step

        return summaries

    def get_training_history(self) -> List[dict]:
        return self.training_history

    def state_dict(self) -> dict:
        """Return the trainer state for checkpointing."""
        return {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "config": self.config.__dict__,
        }
