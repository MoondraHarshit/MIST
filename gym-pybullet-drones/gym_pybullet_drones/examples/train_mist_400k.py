"""Train MIST (MAPPO + context encoder) for 400k steps and evaluate.

Saves results to results/mappo_comparison/20260504_180036/mist_400k/
so they can be merged with the existing vanilla-MAPPO and MADDPG results.

Usage:
    python train_mist_400k.py
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.control.MISTMetaLearner import MISTMetaLearner
from gym_pybullet_drones.marl import CooperativePayloadEnv, MAPPOTrainer
from gym_pybullet_drones.marl.mappo import MAPPOConfig
from gym_pybullet_drones.marl.payload_env import EnvConfig

SCENARIOS: list[np.ndarray] = [
    np.array([0, 0], dtype=int),
    np.array([1, 0], dtype=int),
    np.array([0, 1], dtype=int),
    np.array([1, 1], dtype=int),
    np.array([2, 0], dtype=int),
    np.array([0, 2], dtype=int),
    np.array([2, 1], dtype=int),
]

OUTPUT_DIR = Path(__file__).parent.parent.parent / "results/mappo_comparison/20260504_180036/mist_400k"

TOTAL_TIMESTEPS = 400_000
NUM_DRONES = 2
EPISODE_LENGTH = 200
FAILURE_STEP = 100
PAYLOAD_MASS = 0.02
LATENT_DIM = 32
HIDDEN_DIM = 256
LEARNING_RATE = 3e-4
ROLLOUT_LENGTH = 512
PPO_EPOCHS = 8
MINIBATCH_SIZE = 512
EVAL_EPISODES = 5
SEED = 0
DEVICE = "cpu"
ENCODER_EPISODES = 27
ENCODER_EPOCHS = 50


def scenario_name(s: np.ndarray) -> str:
    states = ["nom", "deg", "fail"]
    return f"[{','.join(map(str,s.tolist()))}] {'_'.join(states[i] for i in s.tolist())}"


def aggregate(summaries: list[dict]) -> dict:
    rewards = [s["episode_reward"] for s in summaries]
    lengths = [s["episode_length"] for s in summaries]
    target = np.array([0.0, 0.0, 0.5], dtype=float)
    drifts = [float(np.linalg.norm(np.asarray(s["payload_pos"], float) - target))
              for s in summaries]
    vels = [float(np.linalg.norm(np.asarray(s["payload_vel"], float)))
            for s in summaries]
    return {
        "num_episodes": len(summaries),
        "reward_mean": float(np.mean(rewards)),
        "reward_std": float(np.std(rewards)),
        "episode_length_mean": float(np.mean(lengths)),
        "payload_drift_mean": float(np.mean(drifts)),
        "payload_drift_std": float(np.std(drifts)),
        "payload_velocity_mean": float(np.mean(vels)),
        "payload_velocity_std": float(np.std(vels)),
    }


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # --- Phase 1: train encoder ---
    print("\n=== Phase 1: Train Context Encoder ===")
    learner = MISTMetaLearner(
        num_drones=NUM_DRONES,
        obs_dim=NUM_DRONES * 12,
        action_dim=4,
        latent_dim=LATENT_DIM,
        payload_mass=PAYLOAD_MASS,
        learning_rate=1e-3,
        device=DEVICE,
    )
    print(f"Collecting {ENCODER_EPISODES} episodes ...")
    trajectories = learner.collect_task_data(
        num_episodes=ENCODER_EPISODES,
        episode_length=EPISODE_LENGTH,
        gui=False,
    )
    print(f"Training encoder for {ENCODER_EPOCHS} epochs ...")
    learner.train_encoder(
        trajectories=trajectories,
        num_epochs=ENCODER_EPOCHS,
        batch_size=32,
    )
    enc_path = OUTPUT_DIR / "encoder_checkpoint.pt"
    learner.save_checkpoint(str(enc_path))
    encoder = learner.context_encoder
    print(f"Encoder saved -> {enc_path}")

    # --- Phase 2: train MAPPO+Encoder ---
    print(f"\n=== Phase 2: Train MAPPO+Encoder ({TOTAL_TIMESTEPS} steps, warmup_frac=0.15) ===")
    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=NUM_DRONES,
            episode_length=EPISODE_LENGTH,
            gui=False,
            payload_mass=PAYLOAD_MASS,
            failure_injection_step=FAILURE_STEP,
        )
    )
    config = MAPPOConfig(
        total_timesteps=TOTAL_TIMESTEPS,
        rollout_length=ROLLOUT_LENGTH,
        epochs=PPO_EPOCHS,
        minibatch_size=MINIBATCH_SIZE,
        hidden_dim=HIDDEN_DIM,
        learning_rate=LEARNING_RATE,
        log_interval_updates=10,
        device=DEVICE,
        latent_warmup_frac=0.15,
    )
    trainer = MAPPOTrainer(env, config, context_encoder=encoder)
    t0 = time.time()
    try:
        summaries = trainer.train(seed=SEED)
    finally:
        env.close()
    print(f"Training done in {time.time()-t0:.1f}s, {len(summaries)} episodes")

    state = trainer.state_dict()
    torch.save(state, OUTPUT_DIR / "checkpoint.pt")
    (OUTPUT_DIR / "episode_summaries.json").write_text(
        json.dumps(summaries, indent=2, default=lambda v: v.tolist() if isinstance(v, np.ndarray) else v)
    )

    # --- Phase 3: evaluate ---
    print("\n=== Phase 3: Evaluate ===")
    env2 = CooperativePayloadEnv(
        EnvConfig(
            num_drones=NUM_DRONES,
            episode_length=EPISODE_LENGTH,
            gui=False,
            payload_mass=PAYLOAD_MASS,
            failure_injection_step=FAILURE_STEP,
        )
    )
    eval_trainer = MAPPOTrainer(env2, config, context_encoder=encoder)
    eval_trainer.actor.load_state_dict(state["actor"])
    eval_trainer.critic.load_state_dict(state["critic"])

    results: dict[str, dict] = {}
    try:
        for scenario in SCENARIOS:
            name = scenario_name(scenario)
            eps = eval_trainer.evaluate(
                num_episodes=EVAL_EPISODES,
                failure_config=scenario,
                failure_step=FAILURE_STEP,
                seed=SEED,
            )
            results[name] = aggregate(eps)
            r = results[name]
            print(f"  {name:<22} reward={r['reward_mean']:+7.3f}±{r['reward_std']:.3f}  drift={r['payload_drift_mean']:.3f}")
    finally:
        env2.close()

    (OUTPUT_DIR / "scenario_evaluation.json").write_text(
        json.dumps(results, indent=2)
    )
    print(f"\nResults saved -> {OUTPUT_DIR}/scenario_evaluation.json")

    means = [v["reward_mean"] for v in results.values()]
    drifts = [v["payload_drift_mean"] for v in results.values()]
    print(f"Mean reward: {np.mean(means):+.3f}  Mean drift: {np.mean(drifts):.3f}")


if __name__ == "__main__":
    main()
