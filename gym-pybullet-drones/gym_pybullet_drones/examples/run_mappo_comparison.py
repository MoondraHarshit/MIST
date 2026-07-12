"""End-to-end comparison: vanilla MAPPO vs MAPPO+Encoder vs MADDPG.

Phases
------
1. Train the MIST context encoder on diverse failure trajectories.
2. Train vanilla MAPPO (no encoder) with mid-episode faults injected.
3. Train MAPPO + frozen encoder with mid-episode faults injected.
4. Train MADDPG baseline.
5. Evaluate all three across 7 failure scenarios and print a 3-way table.

Results are saved under --output-dir.

Usage
-----
python run_mappo_comparison.py                          # sensible defaults
python run_mappo_comparison.py --total-timesteps 400000 --encoder-episodes 27
python run_mappo_comparison.py --skip-encoder-training --encoder-checkpoint path/enc.pt
python run_mappo_comparison.py --skip-maddpg            # skip MADDPG phase
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.control.ContextEncoder import ContextEncoder
from gym_pybullet_drones.control.MISTMetaLearner import MISTMetaLearner
from gym_pybullet_drones.marl import CooperativePayloadEnv, MAPPOTrainer
from gym_pybullet_drones.marl.maddpg import MADDPGConfig, MADDPGTrainer
from gym_pybullet_drones.marl.mappo import MAPPOConfig
from gym_pybullet_drones.marl.payload_env import EnvConfig

# ------------------------------------------------------------------
# Failure scenarios used for both training injection and evaluation
# ------------------------------------------------------------------
SCENARIOS: list[np.ndarray] = [
    np.array([0, 0], dtype=int),  # both nominal
    np.array([1, 0], dtype=int),  # drone-0 degraded
    np.array([0, 1], dtype=int),  # drone-1 degraded
    np.array([1, 1], dtype=int),  # both degraded
    np.array([2, 0], dtype=int),  # drone-0 failed
    np.array([0, 2], dtype=int),  # drone-1 failed
    np.array([2, 1], dtype=int),  # drone-0 failed, drone-1 degraded
]


# ======================================================================
# CLI
# ======================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="MAPPO vs MAPPO+Encoder comparison")

    # Shared env settings
    p.add_argument("--num-drones", type=int, default=2)
    p.add_argument("--episode-length", type=int, default=200,
                   help="Max steps per episode")
    p.add_argument("--failure-step", type=int, default=100,
                   help="Step within episode where fault is injected")
    p.add_argument("--payload-mass", type=float, default=0.02)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--seed", type=int, default=0)

    # Encoder training
    p.add_argument("--encoder-episodes", type=int, default=27,
                   help="Episodes for encoder data collection (covers all 3^n configs 3x)")
    p.add_argument("--encoder-epochs", type=int, default=50)
    p.add_argument("--encoder-batch-size", type=int, default=32)
    p.add_argument("--latent-dim", type=int, default=32)
    p.add_argument("--skip-encoder-training", action="store_true")
    p.add_argument("--encoder-checkpoint", type=str, default=None,
                   help="Path to a pre-trained encoder checkpoint (required with --skip-encoder-training)")

    # MAPPO training (shared for both MAPPO variants)
    p.add_argument("--total-timesteps", type=int, default=200_000,
                   help="Total env steps for each MAPPO variant (400k shows clearer convergence)")
    p.add_argument("--rollout-length", type=int, default=512)
    p.add_argument("--ppo-epochs", type=int, default=8)
    p.add_argument("--minibatch-size", type=int, default=512)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--learning-rate", type=float, default=3e-4)
    p.add_argument("--log-interval", type=int, default=10)

    # MADDPG training
    p.add_argument("--maddpg-timesteps", type=int, default=None,
                   help="Total env steps for MADDPG (default: same as --total-timesteps)")
    p.add_argument("--skip-maddpg", action="store_true",
                   help="Skip MADDPG training and evaluation phases")

    # Evaluation
    p.add_argument("--eval-episodes", type=int, default=5,
                   help="Episodes per scenario during evaluation")

    # Output
    p.add_argument("--output-dir", type=str, default="results/mappo_comparison")

    return p.parse_args()


# ======================================================================
# Phase 1 — train context encoder
# ======================================================================

def train_encoder(args: argparse.Namespace, output_dir: Path) -> ContextEncoder:
    _banner("PHASE 1 — Train Context Encoder")

    learner = MISTMetaLearner(
        num_drones=args.num_drones,
        obs_dim=args.num_drones * 12,
        action_dim=4,
        latent_dim=args.latent_dim,
        payload_mass=args.payload_mass,
        learning_rate=1e-3,
        device=args.device,
    )

    if args.skip_encoder_training:
        if not args.encoder_checkpoint:
            raise ValueError("--skip-encoder-training requires --encoder-checkpoint")
        learner.load_checkpoint(args.encoder_checkpoint)
        print(f"[Encoder] Loaded from {args.encoder_checkpoint}")
    else:
        print(f"[Encoder] Collecting {args.encoder_episodes} episodes …")
        trajectories = learner.collect_task_data(
            num_episodes=args.encoder_episodes,
            episode_length=args.episode_length,
            gui=False,
        )
        print(f"[Encoder] Training for {args.encoder_epochs} epochs …")
        history = learner.train_encoder(
            trajectories=trajectories,
            num_epochs=args.encoder_epochs,
            batch_size=args.encoder_batch_size,
        )
        enc_path = output_dir / "encoder_checkpoint.pt"
        learner.save_checkpoint(str(enc_path))
        _write_flat_csv(output_dir / "encoder_training_history.csv", history)
        print(f"[Encoder] Checkpoint saved → {enc_path}")

    return learner.context_encoder


# ======================================================================
# Phase 2 / 3 — train a MAPPO variant
# ======================================================================

def train_mappo(
    args: argparse.Namespace,
    label: str,
    context_encoder: ContextEncoder | None,
    output_dir: Path,
) -> dict:
    _banner(f"Training — {label}")

    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=args.num_drones,
            episode_length=args.episode_length,
            gui=False,
            payload_mass=args.payload_mass,
            failure_injection_step=args.failure_step,
        )
    )
    config = MAPPOConfig(
        total_timesteps=args.total_timesteps,
        rollout_length=args.rollout_length,
        epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        log_interval_updates=args.log_interval,
        device=args.device,
    )

    trainer = MAPPOTrainer(env, config, context_encoder=context_encoder)
    t0 = time.time()
    try:
        summaries = trainer.train(seed=args.seed)
    finally:
        env.close()
    wall_time = time.time() - t0

    state = trainer.state_dict()
    run_dir = output_dir / label.lower().replace(" ", "_").replace("+", "plus")
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(state, run_dir / "checkpoint.pt")
    _write_flat_csv(run_dir / "training_history.csv", trainer.get_training_history())
    (run_dir / "episode_summaries.json").write_text(
        json.dumps(summaries, indent=2, default=_json_default)
    )

    last_h = trainer.get_training_history()
    last = last_h[-1] if last_h else {}
    print(
        f"[{label}] Done in {wall_time:.1f}s | "
        f"episodes={len(summaries)} | "
        f"actor_loss={last.get('actor_loss', float('nan')):.4f} | "
        f"entropy={last.get('entropy', float('nan')):.4f}"
    )
    return state


# ======================================================================
# Phase 4 — train MADDPG baseline
# ======================================================================

def train_maddpg(args: argparse.Namespace, output_dir: Path) -> dict:
    _banner("Training — MADDPG")

    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=args.num_drones,
            episode_length=args.episode_length,
            gui=False,
            payload_mass=args.payload_mass,
            failure_injection_step=args.failure_step,
        )
    )
    maddpg_ts = args.maddpg_timesteps or args.total_timesteps
    config = MADDPGConfig(
        total_timesteps=maddpg_ts,
        hidden_dim=args.hidden_dim,
        device=args.device,
    )

    trainer = MADDPGTrainer(env, config)
    t0 = time.time()
    try:
        summaries = trainer.train(seed=args.seed)
    finally:
        env.close()
    wall_time = time.time() - t0

    state = trainer.state_dict()
    run_dir = output_dir / "maddpg"
    run_dir.mkdir(parents=True, exist_ok=True)

    torch.save(state, run_dir / "checkpoint.pt")
    _write_flat_csv(run_dir / "training_history.csv", trainer.get_training_history())
    (run_dir / "episode_summaries.json").write_text(
        json.dumps(summaries, indent=2, default=_json_default)
    )

    last_h = trainer.get_training_history()
    last = last_h[-1] if last_h else {}
    print(
        f"[MADDPG] Done in {wall_time:.1f}s | "
        f"episodes={len(summaries)} | "
        f"critic_loss={last.get('critic_loss') or float('nan'):.4f}"
    )
    return state


# ======================================================================
# Phase 5 — evaluate across failure scenarios
# ======================================================================

def evaluate_variant(
    args: argparse.Namespace,
    label: str,
    state_dict: dict,
    context_encoder: ContextEncoder | None,
    output_dir: Path,
) -> dict[str, dict]:
    _banner(f"Evaluation — {label}")

    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=args.num_drones,
            episode_length=args.episode_length,
            gui=False,
            payload_mass=args.payload_mass,
            failure_injection_step=args.failure_step,
        )
    )
    config = MAPPOConfig(
        total_timesteps=args.total_timesteps,
        rollout_length=args.rollout_length,
        epochs=args.ppo_epochs,
        minibatch_size=args.minibatch_size,
        hidden_dim=args.hidden_dim,
        learning_rate=args.learning_rate,
        device=args.device,
    )
    trainer = MAPPOTrainer(env, config, context_encoder=context_encoder)
    trainer.actor.load_state_dict(state_dict["actor"])
    trainer.critic.load_state_dict(state_dict["critic"])

    results: dict[str, dict] = {}
    try:
        for scenario in SCENARIOS:
            name = _scenario_name(scenario)
            summaries = trainer.evaluate(
                num_episodes=args.eval_episodes,
                failure_config=scenario,
                failure_step=args.failure_step,
                seed=args.seed,
            )
            results[name] = _aggregate(summaries)
            r = results[name]
            print(
                f"  {name:<22} reward={r['reward_mean']:+7.3f}±{r['reward_std']:.3f}  "
                f"drift={r['payload_drift_mean']:.3f}  "
                f"length={r['episode_length_mean']:.0f}"
            )
    finally:
        env.close()

    run_dir = output_dir / label.lower().replace(" ", "_").replace("+", "plus")
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scenario_evaluation.json").write_text(
        json.dumps(results, indent=2, default=_json_default)
    )
    _write_scenario_csv(run_dir / "scenario_evaluation.csv", results)
    return results


def evaluate_maddpg(
    args: argparse.Namespace,
    state_dict: dict,
    output_dir: Path,
) -> dict[str, dict]:
    _banner("Evaluation — MADDPG")

    env = CooperativePayloadEnv(
        EnvConfig(
            num_drones=args.num_drones,
            episode_length=args.episode_length,
            gui=False,
            payload_mass=args.payload_mass,
            failure_injection_step=args.failure_step,
        )
    )
    maddpg_ts = args.maddpg_timesteps or args.total_timesteps
    config = MADDPGConfig(total_timesteps=maddpg_ts, hidden_dim=args.hidden_dim, device=args.device)
    trainer = MADDPGTrainer(env, config)
    trainer.actor.load_state_dict(state_dict["actor"])

    results: dict[str, dict] = {}
    try:
        for scenario in SCENARIOS:
            name = _scenario_name(scenario)
            summaries = trainer.evaluate(
                num_episodes=args.eval_episodes,
                failure_config=scenario,
                failure_step=args.failure_step,
                seed=args.seed,
            )
            results[name] = _aggregate(summaries)
            r = results[name]
            print(
                f"  {name:<22} reward={r['reward_mean']:+7.3f}±{r['reward_std']:.3f}  "
                f"drift={r['payload_drift_mean']:.3f}  "
                f"length={r['episode_length_mean']:.0f}"
            )
    finally:
        env.close()

    run_dir = output_dir / "maddpg"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scenario_evaluation.json").write_text(
        json.dumps(results, indent=2, default=_json_default)
    )
    _write_scenario_csv(run_dir / "scenario_evaluation.csv", results)
    return results


# ======================================================================
# Comparison table
# ======================================================================

def print_comparison_table(
    vanilla: dict[str, dict],
    with_enc: dict[str, dict],
    maddpg: dict[str, dict] | None = None,
) -> None:
    _banner("COMPARISON TABLE")

    has_maddpg = maddpg is not None
    if has_maddpg:
        hdr = (
            f"{'Scenario':<22} | "
            f"{'Vanilla':>12} {'drift':>7} | "
            f"{'MADDPG':>12} {'drift':>7} | "
            f"{'Enc':>12} {'drift':>7} | "
            f"{'Δ(Enc-Van)':>10} {'Δdrift':>7}"
        )
    else:
        hdr = (
            f"{'Scenario':<22} | "
            f"{'Vanilla reward':>14} {'drift':>7} {'len':>5} | "
            f"{'Enc reward':>14} {'drift':>7} {'len':>5} | "
            f"{'Δreward':>8} {'Δdrift':>7}"
        )
    print(hdr)
    print("-" * len(hdr))

    delta_rewards, delta_drifts = [], []
    for scenario in SCENARIOS:
        name = _scenario_name(scenario)
        v = vanilla[name]
        e = with_enc[name]
        dr = e["reward_mean"] - v["reward_mean"]
        dd = e["payload_drift_mean"] - v["payload_drift_mean"]
        delta_rewards.append(dr)
        delta_drifts.append(dd)
        marker = " ◀" if dr > 0 else ""
        if has_maddpg:
            m = maddpg[name]
            print(
                f"{name:<22} | "
                f"{v['reward_mean']:>+12.3f}  {v['payload_drift_mean']:>7.3f} | "
                f"{m['reward_mean']:>+12.3f}  {m['payload_drift_mean']:>7.3f} | "
                f"{e['reward_mean']:>+12.3f}  {e['payload_drift_mean']:>7.3f} | "
                f"{dr:>+10.3f}  {dd:>+7.3f}{marker}"
            )
        else:
            print(
                f"{name:<22} | "
                f"{v['reward_mean']:>+12.3f}  {v['payload_drift_mean']:>7.3f}  {v['episode_length_mean']:>5.0f} | "
                f"{e['reward_mean']:>+12.3f}  {e['payload_drift_mean']:>7.3f}  {e['episode_length_mean']:>5.0f} | "
                f"{dr:>+8.3f}  {dd:>+7.3f}{marker}"
            )

    sep = "-" * len(hdr)
    print(sep)
    if has_maddpg:
        vm_all = np.mean([vanilla[_scenario_name(s)]["reward_mean"] for s in SCENARIOS])
        mm_all = np.mean([maddpg[_scenario_name(s)]["reward_mean"] for s in SCENARIOS])
        em_all = np.mean([with_enc[_scenario_name(s)]["reward_mean"] for s in SCENARIOS])
        vd_all = np.mean([vanilla[_scenario_name(s)]["payload_drift_mean"] for s in SCENARIOS])
        md_all = np.mean([maddpg[_scenario_name(s)]["payload_drift_mean"] for s in SCENARIOS])
        ed_all = np.mean([with_enc[_scenario_name(s)]["payload_drift_mean"] for s in SCENARIOS])
        print(
            f"{'MEAN':<22} | "
            f"{vm_all:>+12.3f}  {vd_all:>7.3f} | "
            f"{mm_all:>+12.3f}  {md_all:>7.3f} | "
            f"{em_all:>+12.3f}  {ed_all:>7.3f} | "
            f"{np.mean(delta_rewards):>+10.3f}  {np.mean(delta_drifts):>+7.3f}"
        )
    else:
        print(
            f"{'MEAN':<22} | "
            f"{'':>14} {'':>7} {'':>5} | "
            f"{'':>14} {'':>7} {'':>5} | "
            f"{np.mean(delta_rewards):>+8.3f}  {np.mean(delta_drifts):>+7.3f}"
        )
    print()
    wins = sum(1 for d in delta_rewards if d > 0)
    print(
        f"Encoder improves reward in {wins}/{len(SCENARIOS)} scenarios, "
        f"mean Δreward = {np.mean(delta_rewards):+.3f}, "
        f"mean Δdrift = {np.mean(delta_drifts):+.3f} m"
    )


# ======================================================================
# Helpers
# ======================================================================

def _banner(text: str) -> None:
    bar = "=" * 70
    print(f"\n{bar}\n  {text}\n{bar}")


def _scenario_name(s: np.ndarray) -> str:
    states = ["nom", "deg", "fail"]
    tags = "_".join(states[i] for i in s.tolist())
    return f"[{','.join(map(str,s.tolist()))}] {tags}"


def _aggregate(summaries: list[dict]) -> dict:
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


def _write_flat_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def _write_scenario_csv(path: Path, results: dict[str, dict]) -> None:
    if not results:
        return
    first = next(iter(results.values()))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["scenario"] + list(first.keys()))
        w.writeheader()
        for name, row in results.items():
            w.writerow({"scenario": name, **row})


def _json_default(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    return v


def _copy_figure_script(output_dir: Path) -> None:
    """Copy generate_figures.py into the run directory so figures can be regenerated later."""
    import shutil
    src = Path(__file__).parent / "generate_figures.py"
    if src.exists():
        shutil.copy(src, output_dir / "generate_figures.py")


# ======================================================================
# main
# ======================================================================

def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    ts = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / ts
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "args.json").write_text(json.dumps(vars(args), indent=2))
    print(f"[Run] output_dir = {output_dir}")

    t_total = time.time()

    # ---- Phase 1: encoder ----
    encoder = train_encoder(args, output_dir)

    # ---- Phase 2: vanilla MAPPO ----
    vanilla_state = train_mappo(args, "Vanilla MAPPO", context_encoder=None, output_dir=output_dir)

    # ---- Phase 3: MAPPO + encoder ----
    enc_state = train_mappo(args, "MAPPO + Encoder", context_encoder=encoder, output_dir=output_dir)

    # ---- Phase 4: MADDPG ----
    maddpg_state = None
    maddpg_results = None
    if not args.skip_maddpg:
        maddpg_state = train_maddpg(args, output_dir)

    # ---- Phase 5: evaluate ----
    vanilla_results = evaluate_variant(args, "Vanilla MAPPO", vanilla_state, None, output_dir)
    enc_results = evaluate_variant(args, "MAPPO + Encoder", enc_state, encoder, output_dir)
    if maddpg_state is not None:
        maddpg_results = evaluate_maddpg(args, maddpg_state, output_dir)

    # ---- Comparison table ----
    print_comparison_table(vanilla_results, enc_results, maddpg_results)

    # ---- Save combined results ----
    combined = {
        "args": vars(args),
        "run_timestamp": ts,
        "total_wall_time_sec": float(time.time() - t_total),
        "vanilla_mappo": vanilla_results,
        "mappo_with_encoder": enc_results,
    }
    if maddpg_results is not None:
        combined["maddpg"] = maddpg_results
    (output_dir / "comparison.json").write_text(
        json.dumps(combined, indent=2, default=_json_default)
    )

    # ---- Copy figure generator into the run directory ----
    _copy_figure_script(output_dir)

    print(f"\n[Run] All results saved to {output_dir}")
    print(f"[Run] Total wall time: {time.time() - t_total:.1f}s")


if __name__ == "__main__":
    main()
