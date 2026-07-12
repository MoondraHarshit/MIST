"""Multi-agent wrapper for cooperative payload transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pybullet as p

from gym_pybullet_drones.envs.MISTPayloadAviary import MISTPayloadAviary


@dataclass
class EnvConfig:
    """Configuration for cooperative payload MARL rollouts."""

    num_drones: int = 2
    episode_length: int = 500
    gui: bool = False
    record: bool = False
    payload_mass: float = 0.02
    history_size: int = 20
    failure_injection_step: Optional[int] = None


class CooperativePayloadEnv:
    """Thin multi-agent wrapper exposing decentralized obs and global state."""

    def __init__(self, config: EnvConfig):
        self.config = config
        self.env = MISTPayloadAviary(
            num_drones=config.num_drones,
            gui=config.gui,
            record=config.record,
            payload_mass=config.payload_mass,
            history_size=config.history_size,
        )
        self.num_agents = config.num_drones
        self.env.reset()
        self.obs_dim = int(self._format_obs(self.env._computeObs()).shape[1])
        self.action_dim = int(self.env.action_space.shape[1])
        self.state_dim = self.num_agents * self.obs_dim
        self.max_steps = config.episode_length
        self._step_count = 0
        self._pending_failure_config: Optional[np.ndarray] = None
        self._default_failure_config: Optional[np.ndarray] = None

    def reset(self, failure_config: Optional[np.ndarray] = None, seed: Optional[int] = None):
        """Reset the env and optionally set a starting failure configuration."""
        _, info = self.env.reset(seed=seed)
        obs = self.env._computeObs()
        self._step_count = 0
        if self.config.failure_injection_step is not None:
            if self._default_failure_config is not None:
                self._pending_failure_config = self._default_failure_config.copy()
            else:
                self._pending_failure_config = self.sample_failure_config()
        else:
            self._pending_failure_config = None
        if failure_config is not None:
            self._set_failure_config(np.asarray(failure_config, dtype=int))
        return self._format_obs(obs), self.get_state(), info

    def schedule_failure(self, failure_config: np.ndarray):
        """Apply a failure configuration later in the episode."""
        self._default_failure_config = np.asarray(failure_config, dtype=int)
        self._pending_failure_config = self._default_failure_config.copy()

    def step(self, actions: np.ndarray):
        """Step the underlying env with normalized per-agent actions."""
        actions = np.asarray(actions, dtype=np.float32)
        actions = np.clip(actions, -1.0, 1.0)

        if (
            self._pending_failure_config is not None
            and self.config.failure_injection_step is not None
            and self._step_count == self.config.failure_injection_step
        ):
            self._set_failure_config(self._pending_failure_config)
            self._pending_failure_config = None

        obs, reward, terminated, truncated, info = self.env.step(actions)
        self._step_count += 1

        done = bool(terminated or truncated or self._step_count >= self.max_steps)
        info = dict(info)
        info["state"] = self.get_state()
        info["team_reward"] = float(np.mean(reward))
        info["payload_metrics"] = self.get_payload_metrics()

        return self._format_obs(obs), np.asarray(reward, dtype=np.float32), done, info

    def get_state(self) -> np.ndarray:
        """Return the centralized state as flattened per-agent observations."""
        obs = self.env._computeObs()
        return self._format_obs(obs).reshape(-1).astype(np.float32)

    def get_payload_metrics(self) -> dict:
        """Return direct payload measurements for logging."""
        payload_pos, payload_quat = p.getBasePositionAndOrientation(
            self.env.payload_id,
            physicsClientId=self.env.CLIENT,
        )
        payload_vel, payload_ang_vel = p.getBaseVelocity(
            self.env.payload_id,
            physicsClientId=self.env.CLIENT,
        )
        payload_rpy = p.getEulerFromQuaternion(payload_quat)
        return {
            "payload_pos": np.asarray(payload_pos, dtype=np.float32),
            "payload_rpy": np.asarray(payload_rpy, dtype=np.float32),
            "payload_vel": np.asarray(payload_vel, dtype=np.float32),
            "payload_ang_vel": np.asarray(payload_ang_vel, dtype=np.float32),
            "health_states": self.env.health_states.copy(),
            "effectiveness": self.env.effectiveness.copy(),
        }

    def sample_failure_config(self) -> np.ndarray:
        """Sample a hidden failure configuration for a task instance."""
        return np.array(
            [np.random.choice([0, 1, 2], p=[0.7, 0.2, 0.1]) for _ in range(self.num_agents)],
            dtype=int,
        )

    def get_trajectory_history(self):
        """Return trajectory history from the underlying env for context encoding."""
        return self.env.getTrajectoryHistory()

    def close(self):
        """Close the underlying PyBullet environment."""
        self.env.close()

    def _set_failure_config(self, failure_config: np.ndarray):
        for drone_id, health_state in enumerate(failure_config):
            self.env.setAgentHealth(drone_id, int(health_state))

    @staticmethod
    def _format_obs(obs: np.ndarray) -> np.ndarray:
        return np.asarray(obs, dtype=np.float32)
