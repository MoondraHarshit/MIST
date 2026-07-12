"""Complete MIST pipeline for multi-drone payload transport with failure adaptation.

This script:
1. Collects training data with various failure scenarios
2. Trains the context encoder
3. Tests adaptation on new failure configurations
4. Evaluates performance metrics
"""

import numpy as np
import argparse
import sys
import json
import csv
from pathlib import Path

# Add gym_pybullet_drones to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from gym_pybullet_drones.control.MISTMetaLearner import MISTMetaLearner
from gym_pybullet_drones.utils.enums import DroneModel, Physics, ActionType, ObservationType


def setup_directories():
    """Create necessary directories for checkpoints and logs."""
    dirs = ['checkpoints', 'logs', 'results']
    for d in dirs:
        Path(d).mkdir(exist_ok=True)
    return dirs


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description='MIST: Meta-Learning for Multi-Drone Payload Transport'
    )
    parser.add_argument('--num-drones', type=int, default=2, help='Number of drones')
    parser.add_argument('--num-episodes', type=int, default=90, help='Number of training episodes')
    parser.add_argument('--episode-length', type=int, default=100, help='Steps per episode')
    parser.add_argument('--num-epochs', type=int, default=30, help='Training epochs')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--learning-rate', type=float, default=1e-3, help='Learning rate')
    parser.add_argument('--latent-dim', type=int, default=32, help='Latent context dimension')
    parser.add_argument('--payload-mass', type=float, default=0.02, help='Payload mass in kg')
    parser.add_argument('--gui', action='store_true', help='Show PyBullet GUI')
    parser.add_argument('--device', type=str, default='cpu', choices=['cpu', 'cuda'])
    parser.add_argument('--skip-training', action='store_true', help='Skip training phase')
    parser.add_argument('--load-checkpoint', type=str, default=None, help='Load checkpoint')
    parser.add_argument('--wandb', action='store_true', help='Log to Weights & Biases')
    parser.add_argument('--failure-injection-step', type=int, default=50, help='Inject failures during testing at this step; negative means apply from the start')
    parser.add_argument('--eval-episodes', type=int, default=5, help='Evaluation episodes per test scenario')
    parser.add_argument('--eval-seed', type=int, default=123, help='Base random seed for evaluation')
    
    return parser.parse_args()


def print_header(text):
    """Print formatted header."""
    print("\n" + "="*80)
    print(f"  {text}")
    print("="*80)


def phase_data_collection(learner, args):
    """Phase 1: Collect training data."""
    print_header("PHASE 1: DATA COLLECTION")
    
    print("\nCollecting trajectories from diverse failure scenarios...")
    print(f"  - Episodes: {args.num_episodes}")
    print(f"  - Episode length: {args.episode_length} steps")
    print(f"  - Num drones: {args.num_drones}")
    print(f"  - Health states: 0=nominal, 1=degraded, 2=failed")
    
    trajectories = learner.collect_task_data(
        num_episodes=args.num_episodes,
        episode_length=args.episode_length,
        gui=args.gui
    )
    
    print(f"\n✓ Collected {len(trajectories)} training episodes")
    
    return trajectories


def phase_training(learner, trajectories, args):
    """Phase 2: Train context encoder."""
    print_header("PHASE 2: ENCODER TRAINING")
    
    print("\nTraining context encoder to infer agent health states...")
    print(f"  - Epochs: {args.num_epochs}")
    print(f"  - Batch size: {args.batch_size}")
    print(f"  - Learning rate: {args.learning_rate}")
    
    training_history = learner.train_encoder(
        trajectories=trajectories,
        num_epochs=args.num_epochs,
        batch_size=args.batch_size
    )
    
    # Save checkpoint
    checkpoint_path = f"checkpoints/mist_encoder_d{args.num_drones}.pt"
    learner.save_checkpoint(checkpoint_path)
    
    print(f"\n✓ Training complete. Checkpoint saved to {checkpoint_path}")
    
    return checkpoint_path, training_history


def phase_testing(learner, args):
    """Phase 3: Test adaptation on failure scenarios."""
    print_header("PHASE 3: ADAPTATION TESTING")
    
    # Define test scenarios
    test_scenarios = [
        np.array([0, 0]),  # Both nominal
        np.array([1, 0]),  # One degraded
        np.array([0, 1]),  # Other degraded
        np.array([1, 1]),  # Both degraded
        np.array([2, 0]),  # One failed
        np.array([0, 2]),  # Other failed
        np.array([2, 1]),  # One failed, one degraded
    ]
    
    print(f"\nTesting adaptation on {len(test_scenarios)} failure scenarios:")
    print("  Health states: 0=nominal, 1=degraded, 2=failed\n")
    
    results = {}
    
    for scenario in test_scenarios:
        scenario_name = f"config_{'_'.join(map(str, scenario))}"
        print(f"\nScenario: {scenario}")

        episode_summaries = []
        for episode_idx in range(args.eval_episodes):
            summary = learner.test_adaptation(
                failure_config=scenario,
                num_steps=args.episode_length,
                failure_injection_step=None if args.failure_injection_step < 0 else args.failure_injection_step,
                seed=args.eval_seed + episode_idx,
                gui=args.gui
            )
            episode_summaries.append(summary)

        results[scenario_name] = _aggregate_meta_results(episode_summaries)
    
    print_header("TEST RESULTS SUMMARY")
    
    print(f"\n{'Failure Config':<20} | {'Reward Mean':<12} | {'Drift Mean (m)':<14} | {'Velocity Mean':<14} | {'Health Acc':<10} | {'Eff MAE':<8}")
    print("-" * 106)
    
    for scenario, result in results.items():
        print(
            f"{scenario:<20} | "
            f"{result['avg_reward_mean']:<12.3f} | "
            f"{result['payload_drift_mean']:<14.3f} | "
            f"{result['avg_velocity_mean']:<14.3f} | "
            f"{result['health_accuracy_mean']:<10.3f} | "
            f"{result['effectiveness_mae_mean']:<8.3f}"
        )
    
    return results


def phase_analysis(results):
    """Phase 4: Analyze and report results."""
    print_header("PHASE 4: RESULT ANALYSIS")
    
    # Extract metrics
    rewards = [r['avg_reward_mean'] for r in results.values()]
    drifts = [r['payload_drift_mean'] for r in results.values()]
    velocities = [r['avg_velocity_mean'] for r in results.values()]
    health_acc = [r['health_accuracy_mean'] for r in results.values()]
    eff_mae = [r['effectiveness_mae_mean'] for r in results.values()]
    
    print("\nPerformance Metrics:")
    print(f"  Average Reward: {np.mean(rewards):.3f} ± {np.std(rewards):.3f}")
    print(f"  Payload Drift: {np.mean(drifts):.3f} ± {np.std(drifts):.3f} m")
    print(f"  Avg Velocity: {np.mean(velocities):.3f} ± {np.std(velocities):.3f} m/s")
    print(f"  Health Accuracy: {np.mean(health_acc):.3f} ± {np.std(health_acc):.3f}")
    print(f"  Effectiveness MAE: {np.mean(eff_mae):.3f} ± {np.std(eff_mae):.3f}")
    
    print("\nKey Findings:")
    print(f"  - Best performance: {max(rewards):.3f} (reward)")
    print(f"  - Worst performance: {min(rewards):.3f} (reward)")
    print(f"  - Performance variance: {np.std(rewards):.3f}")
    
    print("\nInterpretation:")
    print("  - Treat lower drift, lower velocity, higher health accuracy, and lower effectiveness MAE as better.")
    print("  - Reward alone is not enough to judge adaptation quality in this setup.")


def _aggregate_meta_results(summaries):
    return {
        'num_episodes': len(summaries),
        'avg_reward_mean': float(np.mean([summary['avg_reward'] for summary in summaries])),
        'avg_reward_std': float(np.std([summary['avg_reward'] for summary in summaries])),
        'payload_drift_mean': float(np.mean([summary['payload_drift'] for summary in summaries])),
        'payload_drift_std': float(np.std([summary['payload_drift'] for summary in summaries])),
        'avg_velocity_mean': float(np.mean([summary['avg_velocity'] for summary in summaries])),
        'avg_velocity_std': float(np.std([summary['avg_velocity'] for summary in summaries])),
        'health_accuracy_mean': float(np.mean([summary['health_accuracy'] for summary in summaries])),
        'health_accuracy_std': float(np.std([summary['health_accuracy'] for summary in summaries])),
        'effectiveness_mae_mean': float(np.mean([summary['effectiveness_mae'] for summary in summaries])),
        'effectiveness_mae_std': float(np.std([summary['effectiveness_mae'] for summary in summaries])),
        'episodes': summaries,
    }


def _write_meta_eval_csv(path: Path, results: dict):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "num_episodes",
                "avg_reward_mean",
                "avg_reward_std",
                "payload_drift_mean",
                "payload_drift_std",
                "avg_velocity_mean",
                "avg_velocity_std",
                "health_accuracy_mean",
                "health_accuracy_std",
                "effectiveness_mae_mean",
                "effectiveness_mae_std",
            ],
        )
        writer.writeheader()
        for scenario, summary in results.items():
            writer.writerow({"scenario": scenario, **{k: v for k, v in summary.items() if k != "episodes"}})


def _write_training_history_csv(path: Path, history: list[dict]):
    if not history:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)


def main():
    """Main execution pipeline."""
    args = parse_arguments()
    
    # Setup
    print_header("MIST: Meta-Learning Latent State Transitions")
    print("Multi-Drone Cooperative Payload Transport with Failure Adaptation")
    
    setup_directories()
    
    # Initialize meta-learner
    print("\nInitializing meta-learner...")
    learner = MISTMetaLearner(
        num_drones=args.num_drones,
        obs_dim=args.num_drones * 12,  # Flattened kinematic observation (num_drones * 12)
        action_dim=4,  # RPM per motor
        latent_dim=args.latent_dim,
        payload_mass=args.payload_mass,
        learning_rate=args.learning_rate,
        device=args.device,
        use_wandb=args.wandb
    )
    
    # Load checkpoint if provided
    if args.load_checkpoint:
        learner.load_checkpoint(args.load_checkpoint)
    elif args.skip_training:
        raise ValueError("--skip-training requires --load-checkpoint")
    
    print("✓ Meta-learner initialized\n")
    
    # Phase 1: Data Collection
    if not args.skip_training:
        trajectories = phase_data_collection(learner, args)
        
        # Phase 2: Training
        checkpoint_path, training_history = phase_training(learner, trajectories, args)
    else:
        training_history = []
    
    # Phase 3: Testing
    results = phase_testing(learner, args)
    
    # Phase 4: Analysis
    phase_analysis(results)
    
    results_path = Path("results") / "mist_results.json"
    training_history_path = Path("results") / "mist_training_history.json"
    training_history_csv_path = Path("results") / "mist_training_history.csv"
    eval_csv_path = Path("results") / "mist_results.csv"

    results_path.write_text(json.dumps(results, indent=2))
    training_history_path.write_text(json.dumps(training_history, indent=2))
    _write_training_history_csv(training_history_csv_path, training_history)
    _write_meta_eval_csv(eval_csv_path, results)
    
    print_header("PIPELINE COMPLETE")
    print("\nCheckpoints saved to: checkpoints/")
    print("Logs saved to: logs/")
    print(f"Results saved to: {results_path}")
    print(f"Training history saved to: {training_history_path}")


if __name__ == "__main__":
    main()
