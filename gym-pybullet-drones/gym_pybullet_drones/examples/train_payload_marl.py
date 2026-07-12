"""Train cooperative payload transport with MAPPO or MADDPG."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.marl import CooperativePayloadEnv, MADDPGTrainer, MAPPOTrainer
from gym_pybullet_drones.marl.maddpg import MADDPGConfig
from gym_pybullet_drones.marl.mappo import MAPPOConfig
from gym_pybullet_drones.marl.payload_env import EnvConfig


def parse_args():
    parser = argparse.ArgumentParser(description="Train cooperative payload MARL baselines")
    parser.add_argument("--algo", choices=["mappo", "maddpg"], default="mappo")
    parser.add_argument("--total-timesteps", type=int, default=20000)
    parser.add_argument("--episode-length", type=int, default=100)
    parser.add_argument("--failure-step", type=int, default=50)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--payload-mass", type=float, default=0.02)
    parser.add_argument("--rollout-length", type=int, default=512)
    parser.add_argument("--ppo-epochs", type=int, default=8)
    parser.add_argument("--minibatch-size", type=int, default=512)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--eval-episodes", type=int, default=5)
    parser.add_argument("--log-interval-updates", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default="results/marl")
    parser.add_argument("--run-name", type=str, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=2,
            episode_length=args.episode_length,
            gui=args.gui,
            payload_mass=args.payload_mass,
            failure_injection_step=None if args.failure_step < 0 else args.failure_step,
        )
    )

    if args.algo == "mappo":
        trainer = MAPPOTrainer(
            env,
            MAPPOConfig(
                total_timesteps=args.total_timesteps,
                rollout_length=args.rollout_length,
                epochs=args.ppo_epochs,
                minibatch_size=args.minibatch_size,
                hidden_dim=args.hidden_dim,
                log_interval_updates=args.log_interval_updates,
                device=args.device,
            ),
        )
    else:
        trainer = MADDPGTrainer(
            env,
            MADDPGConfig(total_timesteps=args.total_timesteps, device=args.device),
        )

    if env.config.failure_injection_step is not None:
        env.schedule_failure(np.array([0, 2], dtype=int))

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.algo}_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}"
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[TRAIN] algo={args.algo} total_timesteps={args.total_timesteps} "
        f"episode_length={args.episode_length} payload_mass={args.payload_mass} "
        f"output_dir={run_dir}",
        flush=True,
    )

    train_start_time = time.time()
    try:
        summaries = trainer.train(seed=args.seed)
    finally:
        env.close()
    train_wall_time = time.time() - train_start_time

    checkpoint_path = run_dir / "checkpoint.pt"
    episode_json_path = run_dir / "episode_summaries.json"
    episode_csv_path = run_dir / "episode_summaries.csv"
    training_history_json_path = run_dir / "training_history.json"
    training_history_csv_path = run_dir / "training_history.csv"
    eval_json_path = run_dir / "scenario_evaluation.json"
    eval_csv_path = run_dir / "scenario_evaluation.csv"
    result_json_path = run_dir / "result.json"

    import torch

    torch.save(trainer.state_dict(), checkpoint_path)
    episode_json_path.write_text(json.dumps(summaries, indent=2, default=_json_default))
    _write_episode_csv(episode_csv_path, summaries)
    training_history = trainer.get_training_history() if hasattr(trainer, "get_training_history") else []
    training_history_json_path.write_text(json.dumps(training_history, indent=2, default=_json_default))
    _write_flat_csv(training_history_csv_path, training_history)
    scenario_evaluation = _evaluate_scenarios(
        args=args,
        trainer_state=trainer.state_dict(),
    )
    eval_json_path.write_text(json.dumps(scenario_evaluation, indent=2, default=_json_default))
    _write_scenario_csv(eval_csv_path, scenario_evaluation["scenarios"])

    result = {
        "algo": args.algo,
        "episodes_completed": len(summaries),
        "training_wall_time_sec": float(train_wall_time),
        "checkpoint": str(checkpoint_path),
        "episode_summaries_json": str(episode_json_path),
        "episode_summaries_csv": str(episode_csv_path),
        "training_history_json": str(training_history_json_path),
        "training_history_csv": str(training_history_csv_path),
        "scenario_evaluation_json": str(eval_json_path),
        "scenario_evaluation_csv": str(eval_csv_path),
        "last_episode": summaries[-1] if summaries else None,
    }
    result_json_path.write_text(json.dumps(result, indent=2, default=_json_default))
    print(json.dumps(result, indent=2, default=_json_default))


def _json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _write_episode_csv(path: Path, summaries: list[dict]):
    """Persist flat episode metrics as CSV."""
    fieldnames = [
        "episode_reward",
        "episode_length",
        "payload_pos_x",
        "payload_pos_y",
        "payload_pos_z",
        "payload_vel_norm",
        "payload_ang_vel_norm",
        "health_states",
        "effectiveness",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            payload_pos = np.asarray(summary.get("payload_pos", [0.0, 0.0, 0.0]), dtype=float)
            payload_vel = np.asarray(summary.get("payload_vel", [0.0, 0.0, 0.0]), dtype=float)
            payload_ang_vel = np.asarray(summary.get("payload_ang_vel", [0.0, 0.0, 0.0]), dtype=float)
            writer.writerow(
                {
                    "episode_reward": summary.get("episode_reward", 0.0),
                    "episode_length": summary.get("episode_length", 0),
                    "payload_pos_x": payload_pos[0],
                    "payload_pos_y": payload_pos[1],
                    "payload_pos_z": payload_pos[2],
                    "payload_vel_norm": float(np.linalg.norm(payload_vel)),
                    "payload_ang_vel_norm": float(np.linalg.norm(payload_ang_vel)),
                    "health_states": json.dumps(_json_default(summary.get("health_states", []))),
                    "effectiveness": json.dumps(_json_default(summary.get("effectiveness", []))),
                }
            )


def _write_flat_csv(path: Path, rows: list[dict]):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _evaluate_scenarios(args, trainer_state: dict) -> dict:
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
            failure_injection_step=None if args.failure_step < 0 else args.failure_step,
        )
    )
    try:
        if args.algo == "mappo":
            trainer = MAPPOTrainer(
                env,
                MAPPOConfig(
                    total_timesteps=args.total_timesteps,
                    rollout_length=args.rollout_length,
                    epochs=args.ppo_epochs,
                    minibatch_size=args.minibatch_size,
                    hidden_dim=args.hidden_dim,
                    device=args.device,
                ),
            )
            trainer.actor.load_state_dict(trainer_state["actor"])
            trainer.critic.load_state_dict(trainer_state["critic"])
        else:
            trainer = MADDPGTrainer(
                env,
                MADDPGConfig(total_timesteps=args.total_timesteps, device=args.device),
            )
            trainer.actor.load_state_dict(trainer_state["actor"])
            trainer.actor_target.load_state_dict(trainer_state["actor_target"])
            trainer.critic.load_state_dict(trainer_state["critic"])
            trainer.critic_target.load_state_dict(trainer_state["critic_target"])
            trainer.actor_optimizer.load_state_dict(trainer_state["actor_optimizer"])
            trainer.critic_optimizer.load_state_dict(trainer_state["critic_optimizer"])

        scenario_results = {}
        for scenario in scenarios:
            summaries = trainer.evaluate(
                num_episodes=args.eval_episodes,
                failure_config=scenario,
                failure_step=None if args.failure_step < 0 else args.failure_step,
                seed=args.seed,
            )
            scenario_results[_scenario_name(scenario)] = _aggregate_summaries(summaries)
        return {
            "settings": {
                "eval_episodes": args.eval_episodes,
                "failure_step": args.failure_step,
                "episode_length": args.episode_length,
            },
            "scenarios": scenario_results,
        }
    finally:
        env.close()


def _aggregate_summaries(summaries: list[dict]) -> dict:
    reward = np.array([summary["episode_reward"] for summary in summaries], dtype=float)
    target_pos = np.array([0.0, 0.0, 0.5], dtype=float)
    payload_pos = np.array(
        [np.linalg.norm(np.asarray(summary["payload_pos"], dtype=float) - target_pos) for summary in summaries],
        dtype=float,
    )
    payload_vel = np.array([np.linalg.norm(summary["payload_vel"]) for summary in summaries], dtype=float)
    payload_ang_vel = np.array([np.linalg.norm(summary["payload_ang_vel"]) for summary in summaries], dtype=float)
    return {
        "num_episodes": len(summaries),
        "reward_mean": float(np.mean(reward)),
        "reward_std": float(np.std(reward)),
        "payload_drift_mean": float(np.mean(payload_pos)),
        "payload_drift_std": float(np.std(payload_pos)),
        "payload_velocity_mean": float(np.mean(payload_vel)),
        "payload_velocity_std": float(np.std(payload_vel)),
        "payload_ang_vel_mean": float(np.mean(payload_ang_vel)),
        "payload_ang_vel_std": float(np.std(payload_ang_vel)),
        "last_health_states": _json_default(summaries[-1]["health_states"]),
        "last_effectiveness": _json_default(summaries[-1]["effectiveness"]),
    }


def _write_scenario_csv(path: Path, scenario_results: dict):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "num_episodes",
                "reward_mean",
                "reward_std",
                "payload_drift_mean",
                "payload_drift_std",
                "payload_velocity_mean",
                "payload_velocity_std",
                "payload_ang_vel_mean",
                "payload_ang_vel_std",
                "last_health_states",
                "last_effectiveness",
            ],
        )
        writer.writeheader()
        for scenario, summary in scenario_results.items():
            writer.writerow({"scenario": scenario, **summary})


def _scenario_name(scenario: np.ndarray) -> str:
    return f"config_{'_'.join(map(str, scenario.tolist()))}"


if __name__ == "__main__":
    main()
