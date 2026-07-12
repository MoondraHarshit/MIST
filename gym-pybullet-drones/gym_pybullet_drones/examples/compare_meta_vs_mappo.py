"""Comparison harness for MAPPO vs meta adaptation on fixed failure scenarios."""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.control.MISTMetaLearner import MISTMetaLearner
from gym_pybullet_drones.marl import CooperativePayloadEnv, MAPPOTrainer
from gym_pybullet_drones.marl.mappo import MAPPOConfig
from gym_pybullet_drones.marl.payload_env import EnvConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Compare MAPPO against meta adaptation")
    parser.add_argument("--mappo-timesteps", type=int, default=20000)
    parser.add_argument("--episode-length", type=int, default=100)
    parser.add_argument("--failure-step", type=int, default=50)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--payload-mass", type=float, default=0.02)
    parser.add_argument("--meta-checkpoint", type=str, required=True)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--output-json", type=str, default="results/mappo_vs_meta_comparison.json")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    scenarios = [
        np.array([0, 0], dtype=int),
        np.array([1, 0], dtype=int),
        np.array([0, 1], dtype=int),
        np.array([1, 1], dtype=int),
        np.array([2, 0], dtype=int),
        np.array([0, 2], dtype=int),
        np.array([2, 1], dtype=int),
    ]

    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=2,
            episode_length=args.episode_length,
            gui=False,
            payload_mass=args.payload_mass,
            failure_injection_step=args.failure_step,
        )
    )
    trainer = MAPPOTrainer(env, MAPPOConfig(total_timesteps=args.mappo_timesteps, device=args.device))

    try:
        with contextlib.redirect_stdout(sys.stderr):
            trainer.train(seed=args.seed)
        mappo_results = {}
        for scenario in scenarios:
            summaries = trainer.evaluate(
                num_episodes=args.eval_episodes,
                failure_config=scenario,
                failure_step=args.failure_step,
                seed=args.seed,
            )
            mappo_results[_scenario_name(scenario)] = _aggregate_marl_summaries(summaries)
    finally:
        env.close()

    learner = MISTMetaLearner(
        num_drones=2,
        obs_dim=24,
        action_dim=4,
        payload_mass=args.payload_mass,
        device=args.device,
    )
    learner.load_checkpoint(args.meta_checkpoint)

    meta_results = {}
    for scenario in scenarios:
        summaries = []
        for episode_idx in range(args.eval_episodes):
            with contextlib.redirect_stdout(sys.stderr):
                summary = learner.test_adaptation(
                    failure_config=scenario,
                    num_steps=args.episode_length,
                    failure_injection_step=args.failure_step,
                    seed=args.seed + episode_idx,
                    gui=False,
                )
            summaries.append(summary)
        meta_results[_scenario_name(scenario)] = _aggregate_meta_summaries(summaries)

    comparison = {
        "settings": {
            "mappo_timesteps": args.mappo_timesteps,
            "episode_length": args.episode_length,
            "failure_step": args.failure_step,
            "eval_episodes": args.eval_episodes,
            "meta_checkpoint": args.meta_checkpoint,
        },
        "mappo": mappo_results,
        "meta_adaptation": meta_results,
    }
    output_path = Path(args.output_json)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(comparison, indent=2, default=_json_default))
    print(json.dumps(comparison, indent=2, default=_json_default))


def _scenario_name(scenario: np.ndarray) -> str:
    return f"config_{'_'.join(map(str, scenario.tolist()))}"


def _summarize_episode(summary: dict) -> dict:
    payload_pos = np.asarray(summary["payload_pos"], dtype=float)
    target_pos = np.array([0.0, 0.0, 0.5], dtype=float)
    payload_vel = np.asarray(summary["payload_vel"], dtype=float)
    payload_ang_vel = np.asarray(summary["payload_ang_vel"], dtype=float)
    return {
        "episode_reward": float(summary["episode_reward"]),
        "episode_length": int(summary["episode_length"]),
        "payload_drift": float(np.linalg.norm(payload_pos - target_pos)),
        "avg_velocity": float(np.linalg.norm(payload_vel)),
        "payload_ang_vel_norm": float(np.linalg.norm(payload_ang_vel)),
        "health_states": _json_default(summary["health_states"]),
        "effectiveness": _json_default(summary["effectiveness"]),
    }


def _aggregate_marl_summaries(summaries: list[dict]) -> dict:
    rows = [_summarize_episode(summary) for summary in summaries]
    return {
        "mean_episode_reward": float(np.mean([row["episode_reward"] for row in rows])),
        "std_episode_reward": float(np.std([row["episode_reward"] for row in rows])),
        "mean_payload_drift": float(np.mean([row["payload_drift"] for row in rows])),
        "std_payload_drift": float(np.std([row["payload_drift"] for row in rows])),
        "mean_avg_velocity": float(np.mean([row["avg_velocity"] for row in rows])),
        "std_avg_velocity": float(np.std([row["avg_velocity"] for row in rows])),
        "mean_payload_ang_vel_norm": float(np.mean([row["payload_ang_vel_norm"] for row in rows])),
        "std_payload_ang_vel_norm": float(np.std([row["payload_ang_vel_norm"] for row in rows])),
        "eval_episodes": len(rows),
        "last_health_states": rows[-1]["health_states"],
        "last_effectiveness": rows[-1]["effectiveness"],
    }


def _aggregate_meta_summaries(summaries: list[dict]) -> dict:
    return {
        "mean_avg_reward": float(np.mean([summary["avg_reward"] for summary in summaries])),
        "std_avg_reward": float(np.std([summary["avg_reward"] for summary in summaries])),
        "mean_payload_drift": float(np.mean([summary["payload_drift"] for summary in summaries])),
        "std_payload_drift": float(np.std([summary["payload_drift"] for summary in summaries])),
        "mean_avg_velocity": float(np.mean([summary["avg_velocity"] for summary in summaries])),
        "std_avg_velocity": float(np.std([summary["avg_velocity"] for summary in summaries])),
        "mean_health_accuracy": float(np.mean([summary["health_accuracy"] for summary in summaries])),
        "std_health_accuracy": float(np.std([summary["health_accuracy"] for summary in summaries])),
        "mean_effectiveness_mae": float(np.mean([summary["effectiveness_mae"] for summary in summaries])),
        "std_effectiveness_mae": float(np.std([summary["effectiveness_mae"] for summary in summaries])),
        "eval_episodes": len(summaries),
    }


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


if __name__ == "__main__":
    main()
