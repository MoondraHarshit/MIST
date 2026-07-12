"""Lightweight MAPPO implementation for cooperative payload transport."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal

from gym_pybullet_drones.marl.payload_env import CooperativePayloadEnv
from gym_pybullet_drones.control.ContextEncoder import ContextEncoder


def mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    """Build a simple two-layer MLP."""
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, hidden_dim),
        nn.Tanh(),
        nn.Linear(hidden_dim, output_dim),
    )


class SharedGaussianActor(nn.Module):
    """Shared Gaussian actor for homogeneous drone agents."""

    def __init__(self, obs_dim: int, action_dim: int, hidden_dim: int):
        super().__init__()
        self.net = mlp(obs_dim, hidden_dim, action_dim)
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def forward(self, obs: torch.Tensor):
        mean = self.net(obs)
        std = torch.exp(self.log_std).expand_as(mean)
        return Normal(mean, std)


class CentralValueCritic(nn.Module):
    """Centralized critic over the global state."""

    def __init__(self, state_dim: int, hidden_dim: int):
        super().__init__()
        self.net = mlp(state_dim, hidden_dim, 1)

    def forward(self, state: torch.Tensor):
        return self.net(state).squeeze(-1)


@dataclass
class MAPPOConfig:
    """Training hyperparameters for MAPPO."""

    total_timesteps: int = 20_000
    rollout_length: int = 256
    epochs: int = 4
    minibatch_size: int = 256
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    entropy_coef: float = 0.002  # 0.01 overpowers small advantages once critic converges
    entropy_coef_final: float = 0.0005  # linear anneal target; set equal to entropy_coef to disable
    value_coef: float = 0.5
    learning_rate: float = 3e-4
    critic_lr_multiplier: float = 2.0  # critic learns faster; decouples critic noise from actor
    max_grad_norm: float = 0.5
    hidden_dim: int = 128
    device: str = "cpu"
    log_interval_updates: int = 5
    # Encoder latent warmup: scale latent contribution 0→1 over this fraction of training.
    # The actor first learns a base policy on obs alone, then gradually incorporates fault context.
    # Set to 0.0 to disable warmup (latent always at full scale).
    latent_warmup_frac: float = 0.15


class MAPPOTrainer:
    """Minimal centralized-critic MAPPO trainer."""

    def __init__(self, env: CooperativePayloadEnv, config: MAPPOConfig, context_encoder: Optional[ContextEncoder] = None):
        self.env = env
        self.config = config
        self.device = torch.device(config.device)
        self.training_history: List[dict] = []
        self.context_encoder = context_encoder
        if context_encoder is not None:
            context_encoder.to(self.device).eval()
        self._current_latent_scale: float = 1.0  # updated in train() when warmup is active

        latent_dim = context_encoder.latent_dim if context_encoder is not None else 0
        self.actor = SharedGaussianActor(env.obs_dim + latent_dim, env.action_dim, config.hidden_dim).to(self.device)
        self.critic = CentralValueCritic(env.state_dim + latent_dim, config.hidden_dim).to(self.device)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.learning_rate * config.critic_lr_multiplier
        )

    def _get_context_latent(self) -> Optional[np.ndarray]:
        """Query the context encoder using the env's current trajectory history."""
        if self.context_encoder is None:
            return None
        obs_h, act_h, res_h = self.env.get_trajectory_history()
        with torch.no_grad():
            latent, _, _, _ = self.context_encoder(
                torch.as_tensor(obs_h, dtype=torch.float32, device=self.device).unsqueeze(0),
                torch.as_tensor(act_h, dtype=torch.float32, device=self.device).unsqueeze(0),
                torch.as_tensor(res_h, dtype=torch.float32, device=self.device).unsqueeze(0),
            )
        return latent.squeeze(0).cpu().numpy()

    def _augment_obs(self, obs: np.ndarray, latent: Optional[np.ndarray]) -> np.ndarray:
        """Broadcast the team latent and concatenate to per-agent observations."""
        if latent is None:
            return obs
        scaled = latent * self._current_latent_scale
        return np.concatenate([obs, np.tile(scaled[np.newaxis, :], (obs.shape[0], 1))], axis=-1)

    def _augment_state(self, state: np.ndarray, latent: Optional[np.ndarray]) -> np.ndarray:
        """Append the latent to the global state vector."""
        if latent is None:
            return state
        scaled = latent * self._current_latent_scale
        return np.concatenate([state, scaled], axis=-1)

    def train(self, seed: int = 0) -> List[dict]:
        """Run MAPPO training and return episode summaries."""
        torch.manual_seed(seed)
        np.random.seed(seed)

        obs, state, _ = self.env.reset(seed=seed)
        episode_reward = 0.0
        episode_length = 0
        summaries: List[dict] = []
        steps_collected = 0
        self.training_history = []
        train_start_time = time.time()

        while steps_collected < self.config.total_timesteps:
            rollout = self._collect_rollout(obs, state, episode_reward, episode_length)
            steps_collected += rollout["num_env_steps"]

            # Linear entropy annealing: compute fraction AFTER counting steps so the final
            # update correctly reaches entropy_coef_final at the end of training.
            frac = min(1.0, steps_collected / self.config.total_timesteps)
            self._current_entropy_coef = self.config.entropy_coef + frac * (
                self.config.entropy_coef_final - self.config.entropy_coef
            )

            # Latent warmup: encoder context scales 0→1 over latent_warmup_frac of training.
            # Allows actor to first learn a base policy before incorporating noisy encoder context.
            if self.context_encoder is not None and self.config.latent_warmup_frac > 0:
                warmup_frac = self.config.latent_warmup_frac
                self._current_latent_scale = min(1.0, frac / warmup_frac)

            update_metrics = self._update(rollout)

            obs = rollout["next_obs"]
            state = rollout["next_state"]
            episode_reward = rollout["carry_episode_reward"]
            episode_length = rollout["carry_episode_length"]

            for summary in rollout["completed_episodes"]:
                summaries.append(summary)

            elapsed = max(1e-6, time.time() - train_start_time)
            recent_rewards = [summary["episode_reward"] for summary in rollout["completed_episodes"]]
            update_record = (
                {
                    "update": len(self.training_history) + 1,
                    "env_steps": steps_collected,
                    "agent_steps": steps_collected * self.env.num_agents,
                    "episodes_completed": len(summaries),
                    "recent_episode_reward_mean": (
                        float(np.mean(recent_rewards)) if recent_rewards else None
                    ),
                    "carry_episode_reward": float(episode_reward),
                    "carry_episode_length": int(episode_length),
                    "sps": float(steps_collected / elapsed),
                    "latent_scale": float(self._current_latent_scale),
                    **update_metrics,
                }
            )
            self.training_history.append(update_record)

            update_idx = update_record["update"]
            if (
                update_idx == 1
                or update_idx % self.config.log_interval_updates == 0
                or steps_collected >= self.config.total_timesteps
            ):
                reward_text = (
                    f"{update_record['recent_episode_reward_mean']:.3f}"
                    if update_record["recent_episode_reward_mean"] is not None
                    else "n/a"
                )
                print(
                    "[MAPPO] "
                    f"update={update_idx} "
                    f"env_steps={steps_collected}/{self.config.total_timesteps} "
                    f"episodes={len(summaries)} "
                    f"recent_reward={reward_text} "
                    f"actor_loss={update_record['actor_loss']:.4f} "
                    f"value_loss={update_record['value_loss']:.4f} "
                    f"entropy={update_record['entropy']:.4f} "
                    f"ent_coef={update_record['entropy_coef']:.5f} "
                    f"sps={update_record['sps']:.1f}",
                    flush=True,
                )

        return summaries

    def _collect_rollout(
        self,
        obs: np.ndarray,
        state: np.ndarray,
        episode_reward: float,
        episode_length: int,
    ):
        obs_buf = []
        state_buf = []
        action_buf = []
        logprob_buf = []
        reward_buf = []
        done_buf = []
        value_buf = []

        completed_episodes = []
        for _ in range(self.config.rollout_length):
            latent = self._get_context_latent()
            aug_obs = self._augment_obs(obs, latent)
            aug_state = self._augment_state(state, latent)
            obs_tensor = torch.as_tensor(aug_obs, dtype=torch.float32, device=self.device)
            state_tensor = torch.as_tensor(aug_state, dtype=torch.float32, device=self.device).unsqueeze(0)

            with torch.no_grad():
                dist = self.actor(obs_tensor)
                action_tensor = dist.sample()
                logprob_tensor = dist.log_prob(action_tensor).sum(dim=-1)
                value_tensor = self.critic(state_tensor)

            action = action_tensor.cpu().numpy()
            next_obs, reward, done, info = self.env.step(action)
            next_state = info["state"]

            obs_buf.append(aug_obs)
            state_buf.append(aug_state)
            action_buf.append(action)
            logprob_buf.append(logprob_tensor.cpu().numpy())
            reward_buf.append(float(np.mean(reward)))
            done_buf.append(float(done))
            value_buf.append(float(value_tensor.item()))

            episode_reward += float(np.mean(reward))
            episode_length += 1
            obs, state = next_obs, next_state

            if done:
                completed_episodes.append(
                    {
                        "episode_reward": episode_reward,
                        "episode_length": episode_length,
                        **info["payload_metrics"],
                    }
                )
                if self.env.config.failure_injection_step is not None:
                    self.env.schedule_failure(self.env.sample_failure_config())
                obs, state, _ = self.env.reset()
                episode_reward = 0.0
                episode_length = 0

        with torch.no_grad():
            last_latent = self._get_context_latent()
            aug_next_state = self._augment_state(state, last_latent)
            next_state_tensor = torch.as_tensor(aug_next_state, dtype=torch.float32, device=self.device).unsqueeze(0)
            next_value = float(self.critic(next_state_tensor).item())

        returns, advantages = self._gae(reward_buf, value_buf, done_buf, next_value)

        return {
            "obs": np.asarray(obs_buf, dtype=np.float32),
            "states": np.asarray(state_buf, dtype=np.float32),
            "actions": np.asarray(action_buf, dtype=np.float32),
            "logprobs": np.asarray(logprob_buf, dtype=np.float32),
            "values": np.asarray(value_buf, dtype=np.float32),
            "returns": returns.astype(np.float32),
            "advantages": advantages.astype(np.float32),
            "next_obs": obs,
            "next_state": state,
            "completed_episodes": completed_episodes,
            "carry_episode_reward": episode_reward,
            "carry_episode_length": episode_length,
            "num_env_steps": self.config.rollout_length,
        }

    def _gae(self, rewards, values, dones, next_value):
        rewards = np.asarray(rewards, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32)
        dones = np.asarray(dones, dtype=np.float32)
        advantages = np.zeros_like(rewards)
        last_adv = 0.0
        last_value = next_value

        for t in reversed(range(len(rewards))):
            mask = 1.0 - dones[t]
            delta = rewards[t] + self.config.gamma * last_value * mask - values[t]
            last_adv = delta + self.config.gamma * self.config.gae_lambda * mask * last_adv
            advantages[t] = last_adv
            last_value = values[t]

        returns = advantages + values
        return returns, advantages

    def _update(self, rollout):
        obs = torch.as_tensor(rollout["obs"], dtype=torch.float32, device=self.device)
        states = torch.as_tensor(rollout["states"], dtype=torch.float32, device=self.device)
        actions = torch.as_tensor(rollout["actions"], dtype=torch.float32, device=self.device)
        old_logprobs = torch.as_tensor(rollout["logprobs"], dtype=torch.float32, device=self.device)
        old_values_raw = torch.as_tensor(rollout["values"], dtype=torch.float32, device=self.device)
        returns = torch.as_tensor(rollout["returns"], dtype=torch.float32, device=self.device)
        advantages = torch.as_tensor(rollout["advantages"], dtype=torch.float32, device=self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        num_steps, num_agents = actions.shape[0], actions.shape[1]
        flat_obs = obs.reshape(num_steps * num_agents, obs.shape[-1])
        flat_actions = actions.reshape(num_steps * num_agents, self.env.action_dim)
        flat_old_logprobs = old_logprobs.reshape(num_steps * num_agents)
        flat_advantages = advantages.repeat_interleave(num_agents)
        flat_returns = returns.repeat_interleave(num_agents)
        flat_states = states.repeat_interleave(num_agents, dim=0)
        # One critic value per step, broadcast to each agent for clipping reference
        flat_old_values = old_values_raw.repeat_interleave(num_agents)

        total_samples = flat_obs.shape[0]
        actor_losses = []
        value_losses = []
        entropies = []
        approx_kls = []
        clip_fractions = []
        value_clip_fractions = []

        for _ in range(self.config.epochs):
            permutation = torch.randperm(total_samples, device=self.device)
            for start in range(0, total_samples, self.config.minibatch_size):
                idx = permutation[start:start + self.config.minibatch_size]

                # ── Actor forward (its own computation graph) ──────────────────
                dist = self.actor(flat_obs[idx])
                new_logprobs = dist.log_prob(flat_actions[idx]).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_logprobs - flat_old_logprobs[idx])
                unclipped = ratio * flat_advantages[idx]
                clipped = torch.clamp(
                    ratio,
                    1.0 - self.config.clip_coef,
                    1.0 + self.config.clip_coef,
                ) * flat_advantages[idx]
                actor_loss = -torch.min(unclipped, clipped).mean()

                ent_coef = getattr(self, "_current_entropy_coef", self.config.entropy_coef)
                self.actor_optimizer.zero_grad()
                (actor_loss - ent_coef * entropy).backward()
                nn.utils.clip_grad_norm_(self.actor.parameters(), self.config.max_grad_norm)
                self.actor_optimizer.step()

                # ── Critic forward (separate computation graph) ────────────────
                values = self.critic(flat_states[idx])
                old_v = flat_old_values[idx]
                v_clipped = old_v + torch.clamp(
                    values - old_v, -self.config.clip_coef, self.config.clip_coef
                )
                vl_unclipped = (flat_returns[idx] - values).pow(2)
                vl_clipped = (flat_returns[idx] - v_clipped).pow(2)
                value_loss = 0.5 * torch.max(vl_unclipped, vl_clipped).mean()

                self.critic_optimizer.zero_grad()
                (self.config.value_coef * value_loss).backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), self.config.max_grad_norm)
                self.critic_optimizer.step()

                # ── Diagnostics ────────────────────────────────────────────────
                actor_losses.append(float(actor_loss.item()))
                value_losses.append(float(value_loss.item()))
                entropies.append(float(entropy.item()))
                log_ratio = new_logprobs - flat_old_logprobs[idx]
                approx_kls.append(float(((ratio - 1.0) - log_ratio).detach().mean().item()))
                clip_fractions.append(
                    float((torch.abs(ratio - 1.0) > self.config.clip_coef).float().mean().item())
                )
                value_clip_fractions.append(
                    float((torch.abs(values.detach() - old_v) > self.config.clip_coef).float().mean().item())
                )

        with torch.no_grad():
            predicted_values = self.critic(flat_states).detach().cpu().numpy()
        returns_np = flat_returns.detach().cpu().numpy()
        value_var = np.var(returns_np)
        explained_variance = 1.0 - np.var(returns_np - predicted_values) / (value_var + 1e-8)

        return {
            "actor_loss": float(np.mean(actor_losses)) if actor_losses else 0.0,
            "value_loss": float(np.mean(value_losses)) if value_losses else 0.0,
            "entropy": float(np.mean(entropies)) if entropies else 0.0,
            "entropy_coef": float(getattr(self, "_current_entropy_coef", self.config.entropy_coef)),
            "approx_kl": float(np.mean(approx_kls)) if approx_kls else 0.0,
            "clip_fraction": float(np.mean(clip_fractions)) if clip_fractions else 0.0,
            "value_clip_fraction": float(np.mean(value_clip_fractions)) if value_clip_fractions else 0.0,
            "explained_variance": float(explained_variance),
        }

    def select_action(self, obs: np.ndarray, deterministic: bool = True) -> np.ndarray:
        """Select an action for each agent."""
        latent = self._get_context_latent()
        aug_obs = self._augment_obs(obs, latent)
        obs_tensor = torch.as_tensor(aug_obs, dtype=torch.float32, device=self.device)
        with torch.no_grad():
            dist = self.actor(obs_tensor)
            action_tensor = dist.mean if deterministic else dist.sample()
        return action_tensor.cpu().numpy().astype(np.float32)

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
                    action = self.select_action(obs, deterministic=True)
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

    def state_dict(self) -> dict:
        """Return the trainer state for checkpointing."""
        d = {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "config": self.config.__dict__,
            "training_history": self.training_history,
        }
        if self.context_encoder is not None:
            d["context_encoder"] = self.context_encoder.state_dict()
        return d

    def get_training_history(self) -> List[dict]:
        """Return per-update training diagnostics."""
        return list(self.training_history)
