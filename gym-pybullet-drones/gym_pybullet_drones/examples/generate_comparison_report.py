"""Generate a compact report table from MAPPO vs meta comparison results."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args():
    parser = argparse.ArgumentParser(description="Generate Markdown/CSV comparison tables")
    parser.add_argument("--comparison-json", required=True, help="Path to comparison JSON")
    parser.add_argument("--output-dir", default="results/report_compare", help="Output directory")
    return parser.parse_args()


def main():
    args = parse_args()
    comparison_path = Path(args.comparison_json)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = _load_json_with_preamble(comparison_path)
    scenarios = sorted(set(data.get("mappo", {}).keys()) | set(data.get("meta_adaptation", {}).keys()))

    rows = []
    for scenario in scenarios:
        mappo = data.get("mappo", {}).get(scenario, {})
        meta = data.get("meta_adaptation", {}).get(scenario, {})
        rows.append(
            {
                "scenario": scenario,
                "mappo_reward": mappo.get("mean_episode_reward"),
                "meta_reward": meta.get("mean_avg_reward"),
                "mappo_drift": mappo.get("mean_payload_drift"),
                "meta_drift": meta.get("mean_payload_drift"),
                "mappo_velocity": mappo.get("mean_avg_velocity"),
                "meta_velocity": meta.get("mean_avg_velocity"),
                "meta_health_acc": meta.get("mean_health_accuracy"),
                "meta_eff_mae": meta.get("mean_effectiveness_mae"),
            }
        )

    markdown_path = output_dir / "comparison_report.md"
    csv_path = output_dir / "comparison_report.csv"
    summary_path = output_dir / "comparison_summary.json"

    markdown_path.write_text(_build_markdown(data, rows))
    _write_csv(csv_path, rows)
    summary_path.write_text(json.dumps(_build_summary(data, rows), indent=2))

    print(json.dumps({
        "comparison_json": str(comparison_path),
        "markdown_report": str(markdown_path),
        "csv_report": str(csv_path),
        "summary_json": str(summary_path),
    }, indent=2))


def _fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:.3f}"
    return str(value)


def _build_markdown(data: dict, rows: list[dict]) -> str:
    lines = [
        "# MAPPO vs Meta Adaptation",
        "",
        "## Settings",
        "",
        f"- MAPPO timesteps: `{data.get('settings', {}).get('mappo_timesteps', 'n/a')}`",
        f"- Episode length: `{data.get('settings', {}).get('episode_length', 'n/a')}`",
        f"- Failure step: `{data.get('settings', {}).get('failure_step', 'n/a')}`",
        f"- Meta checkpoint: `{data.get('settings', {}).get('meta_checkpoint', 'n/a')}`",
        "",
        "## Scenario Table",
        "",
        "| Scenario | MAPPO Reward | Meta Reward | MAPPO Drift | Meta Drift | MAPPO Vel | Meta Vel | Meta Health Acc | Meta Eff MAE |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in rows:
        lines.append(
            f"| {row['scenario']} | {_fmt(row['mappo_reward'])} | {_fmt(row['meta_reward'])} | "
            f"{_fmt(row['mappo_drift'])} | {_fmt(row['meta_drift'])} | {_fmt(row['mappo_velocity'])} | "
            f"{_fmt(row['meta_velocity'])} | {_fmt(row['meta_health_acc'])} | {_fmt(row['meta_eff_mae'])} |"
        )

    lines.extend([
        "",
        "## Notes",
        "",
        "- Reward values are not directly comparable in absolute scale unless both methods are evaluated under the same reward accumulation convention.",
        "- Drift and velocity are the safer metrics to discuss in a final report.",
        "- If the meta model was evaluated without a meaningful checkpoint, treat the result as a weak baseline only.",
        "",
    ])
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict]):
    fieldnames = list(rows[0].keys()) if rows else [
        "scenario",
        "mappo_reward",
        "meta_reward",
        "mappo_drift",
        "meta_drift",
        "mappo_velocity",
        "meta_velocity",
        "meta_health_acc",
        "meta_eff_mae",
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _build_summary(data: dict, rows: list[dict]) -> dict:
    def mean_for(key: str):
        vals = [row[key] for row in rows if isinstance(row[key], (int, float))]
        return sum(vals) / len(vals) if vals else None

    return {
        "settings": data.get("settings", {}),
        "mean_mappo_reward": mean_for("mappo_reward"),
        "mean_meta_reward": mean_for("meta_reward"),
        "mean_mappo_drift": mean_for("mappo_drift"),
        "mean_meta_drift": mean_for("meta_drift"),
        "mean_mappo_velocity": mean_for("mappo_velocity"),
        "mean_meta_velocity": mean_for("meta_velocity"),
        "mean_meta_health_acc": mean_for("meta_health_acc"),
        "mean_meta_eff_mae": mean_for("meta_eff_mae"),
        "num_scenarios": len(rows),
    }


def _load_json_with_preamble(path: Path) -> dict:
    """Load JSON from a file that may contain log lines before the payload."""
    text = path.read_text()
    start = text.find("{")
    if start == -1:
        raise ValueError(f"No JSON object found in {path}")
    return json.loads(text[start:])


if __name__ == "__main__":
    main()
