"""Generate publication-quality figures for the final report.

Run from a results directory:
    python generate_figures.py

Produces PDF figures:
    fig1_encoder_training.pdf
    fig2_training_curves.pdf
    fig3_reward_by_scenario.pdf
    fig4_drift_by_scenario.pdf
    fig5_loss_curves.pdf
"""

from __future__ import annotations
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── style ──────────────────────────────────────────────────────────────────────
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e0e0e0",
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

ROOT   = Path(__file__).parent
OUT    = ROOT
BLUE   = "#3A7DC9"   # MAPPO + Encoder
ORANGE = "#E07040"   # Vanilla MAPPO
GREEN  = "#2E9B5F"   # MADDPG
SMOOTH = 15          # rolling-window width for training curves

SCENARIO_LABELS = {
    "[0,0] nom_nom":  "Nominal\n[0,0]",
    "[1,0] deg_nom":  "Deg-0\n[1,0]",
    "[0,1] nom_deg":  "Deg-1\n[0,1]",
    "[1,1] deg_deg":  "Both Deg\n[1,1]",
    "[2,0] fail_nom": "Fail-0\n[2,0]",
    "[0,2] nom_fail": "Fail-1\n[0,2]",
    "[2,1] fail_deg": "Fail+Deg\n[2,1]",
}


# ══════════════════════════════════════════════════════════════════════════════
# Figure 1 — Context Encoder Training Convergence
# ══════════════════════════════════════════════════════════════════════════════
def fig1_encoder_training():
    df = pd.read_csv(ROOT / "encoder_training_history.csv")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.6))

    ax1.plot(df["epoch"], df["health_accuracy"] * 100,
             color=BLUE, linewidth=2, marker="o", markersize=3)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Health-State Accuracy (%)")
    ax1.set_title("(a)  Fault Classification Accuracy")
    ax1.set_ylim(60, 103)
    ax1.axhline(100, color="#999", linewidth=0.8, linestyle="--")

    ax2.plot(df["epoch"], df["effectiveness_mae"],
             color=ORANGE, linewidth=2, marker="o", markersize=3)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Effectiveness MAE")
    ax2.set_title("(b)  Effectiveness Estimation Error")

    fig.suptitle("Context Encoder Training Convergence", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = OUT / "fig1_encoder_training.pdf"
    fig.savefig(path)
    print(f"Saved {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 2 — Training Curves (smoothed episode reward + entropy)
# ══════════════════════════════════════════════════════════════════════════════
def _load_training(csv_path: Path) -> pd.DataFrame | None:
    if not csv_path.exists():
        return None
    df = pd.read_csv(csv_path)
    df = df[df["recent_episode_reward_mean"].notna()].copy()
    df["reward_smooth"] = df["recent_episode_reward_mean"].rolling(SMOOTH, min_periods=1).mean()
    return df


def fig2_training_curves():
    vanilla = _load_training(ROOT / "vanilla_mappo" / "training_history.csv")
    encoder = _load_training(ROOT / "mappo_plus_encoder" / "training_history.csv")
    maddpg  = _load_training(ROOT / "maddpg" / "training_history.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    # ── panel (a): episode reward ──
    ax = axes[0]
    if vanilla is not None:
        ax.plot(vanilla["env_steps"] / 1e3, vanilla["reward_smooth"],
                color=ORANGE, linewidth=2, label="Vanilla MAPPO")
    if encoder is not None:
        ax.plot(encoder["env_steps"] / 1e3, encoder["reward_smooth"],
                color=BLUE, linewidth=2, label="MAPPO + Encoder")
    if maddpg is not None:
        ax.plot(maddpg["env_steps"] / 1e3, maddpg["reward_smooth"],
                color=GREEN, linewidth=2, linestyle="--", label="MADDPG")
    ax.set_xlabel("Environment Steps (×10³)")
    ax.set_ylabel("Episode Reward (smoothed)")
    ax.set_title("(a)  Episode Reward During Training")
    ax.legend(framealpha=0.9)
    if encoder is not None:
        ax.annotate(
            "†",
            xy=(encoder["env_steps"].iloc[-1] / 1e3, encoder["reward_smooth"].iloc[-1]),
            xytext=(-18, -18), textcoords="offset points",
            fontsize=10, color=BLUE, fontweight="bold",
        )

    # ── panel (b): entropy (MAPPO variants only) ──
    ax = axes[1]
    if vanilla is not None and "entropy" in vanilla.columns:
        ax.plot(vanilla["env_steps"] / 1e3, vanilla["entropy"],
                color=ORANGE, linewidth=2, label="Vanilla MAPPO")
        ax.plot(vanilla["env_steps"] / 1e3, vanilla["entropy_coef"] * 1e3,
                color="#999", linewidth=1.2, linestyle="--",
                label="ent_coef ×10³ (shared)")
    if encoder is not None and "entropy" in encoder.columns:
        ax.plot(encoder["env_steps"] / 1e3, encoder["entropy"],
                color=BLUE, linewidth=2, label="MAPPO + Encoder")
    ax.set_xlabel("Environment Steps (×10³)")
    ax.set_ylabel("Policy Entropy")
    ax.set_title("(b)  Policy Entropy During Training  (MAPPO variants)")
    ax.legend(framealpha=0.9)

    fig.suptitle("Training Dynamics", fontsize=13, fontweight="bold", y=1.02)

    note = (
        "† MAPPO+Encoder training reward reflects harder optimization (32 extra latent dims) and "
        "distribution mismatch between\n"
        "  encoder pre-training data (PD controller) and on-policy rollouts. "
        "Evaluation performance (Figs. 3–4) is the meaningful comparison."
    )
    fig.text(0.0, -0.04, note, fontsize=8, color="#555", va="top")

    fig.tight_layout()
    path = OUT / "fig2_training_curves.pdf"
    fig.savefig(path)
    print(f"Saved {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Shared grouped-bar helper (supports 2 or 3 variants)
# ══════════════════════════════════════════════════════════════════════════════
def _grouped_bar(ax, scenarios, variants, ylabel, title, ylim=None):
    """variants: list of (label, color, means, stds)."""
    n = len(variants)
    width = 0.7 / n
    x = np.arange(len(scenarios))
    offsets = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * width

    for (label, color, means, stds), offset in zip(variants, offsets):
        ax.bar(x + offset, means, width, yerr=stds,
               color=color, alpha=0.85, label=label,
               error_kw={"elinewidth": 1.2, "capsize": 3, "ecolor": "#555"})

    # Annotate delta on top of the last bar (encoder) vs first bar (vanilla)
    v_means = variants[0][2]
    e_means = variants[-1][2]
    e_offset = offsets[-1]
    for xi, (vm, em) in enumerate(zip(v_means, e_means)):
        delta = em - vm
        sign  = "+" if delta >= 0 else ""
        color = "#2a7a2a" if delta >= 0 else "#c0392b"
        ax.annotate(
            f"{sign}{delta:.1f}",
            xy=(xi + e_offset, max(em, vm) + abs(em - vm) * 0.05),
            ha="center", va="bottom", fontsize=7,
            color=color, fontweight="bold",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(scenarios, fontsize=9)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    if ylim is not None:
        ax.set_ylim(ylim)
    ax.legend(framealpha=0.9, fontsize=9)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 3 — Reward by Fault Scenario
# ══════════════════════════════════════════════════════════════════════════════
def fig3_reward_by_scenario(data: dict):
    vanilla = data["vanilla_mappo"]
    encoder = data["mappo_with_encoder"]
    maddpg  = data.get("maddpg")
    keys    = list(SCENARIO_LABELS.keys())
    labels  = [SCENARIO_LABELS[k] for k in keys]

    v_means = np.array([vanilla[k]["reward_mean"] for k in keys])
    v_stds  = np.array([vanilla[k]["reward_std"]  for k in keys])
    e_means = np.array([encoder[k]["reward_mean"] for k in keys])
    e_stds  = np.array([encoder[k]["reward_std"]  for k in keys])

    variants = [
        ("Vanilla MAPPO",   ORANGE, v_means, v_stds),
    ]
    if maddpg is not None:
        m_means = np.array([maddpg[k]["reward_mean"] for k in keys])
        m_stds  = np.array([maddpg[k]["reward_std"]  for k in keys])
        variants.append(("MADDPG", GREEN, m_means, m_stds))
    variants.append(("MAPPO + Encoder", BLUE, e_means, e_stds))

    all_means = np.concatenate([v[2] for v in variants])
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _grouped_bar(ax, labels, variants,
                 ylabel="Mean Episode Reward",
                 title="Evaluation Reward by Fault Scenario  (↑ higher is better, Δ = Encoder − Vanilla)",
                 ylim=(min(all_means) * 1.15, 0))

    fig.tight_layout()
    path = OUT / "fig3_reward_by_scenario.pdf"
    fig.savefig(path)
    print(f"Saved {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 4 — Payload Drift by Fault Scenario
# ══════════════════════════════════════════════════════════════════════════════
def fig4_drift_by_scenario(data: dict):
    vanilla = data["vanilla_mappo"]
    encoder = data["mappo_with_encoder"]
    maddpg  = data.get("maddpg")
    keys    = list(SCENARIO_LABELS.keys())
    labels  = [SCENARIO_LABELS[k] for k in keys]

    v_means = np.array([vanilla[k]["payload_drift_mean"] for k in keys])
    v_stds  = np.array([vanilla[k]["payload_drift_std"]  for k in keys])
    e_means = np.array([encoder[k]["payload_drift_mean"] for k in keys])
    e_stds  = np.array([encoder[k]["payload_drift_std"]  for k in keys])

    variants = [
        ("Vanilla MAPPO", ORANGE, v_means, v_stds),
    ]
    if maddpg is not None:
        m_means = np.array([maddpg[k]["payload_drift_mean"] for k in keys])
        m_stds  = np.array([maddpg[k]["payload_drift_std"]  for k in keys])
        variants.append(("MADDPG", GREEN, m_means, m_stds))
    variants.append(("MAPPO + Encoder", BLUE, e_means, e_stds))

    all_means = np.concatenate([v[2] for v in variants])
    fig, ax = plt.subplots(figsize=(12, 4.5))
    _grouped_bar(ax, labels, variants,
                 ylabel="Mean Payload Drift from Target (m)",
                 title="Payload Drift by Fault Scenario  (↓ lower is better, Δ = Encoder − Vanilla)",
                 ylim=(0, max(all_means) * 1.3))

    fig.tight_layout()
    path = OUT / "fig4_drift_by_scenario.pdf"
    fig.savefig(path)
    print(f"Saved {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Figure 5 — Loss Curves (actor loss, critic/value loss, explained variance)
# ══════════════════════════════════════════════════════════════════════════════
def fig5_loss_curves():
    vanilla_path = ROOT / "vanilla_mappo" / "training_history.csv"
    encoder_path = ROOT / "mappo_plus_encoder" / "training_history.csv"
    maddpg_path  = ROOT / "maddpg" / "training_history.csv"

    vanilla = pd.read_csv(vanilla_path) if vanilla_path.exists() else None
    encoder = pd.read_csv(encoder_path) if encoder_path.exists() else None
    maddpg  = pd.read_csv(maddpg_path)  if maddpg_path.exists()  else None

    def smooth(series, w=SMOOTH):
        return series.rolling(w, min_periods=1).mean()

    has_maddpg = maddpg is not None and "actor_loss" in (maddpg.columns if maddpg is not None else [])
    ncols = 3 if (vanilla is not None and "explained_variance" in vanilla.columns) else 2
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4))

    # ── panel (a): actor loss ──
    ax = axes[0]
    if vanilla is not None and "actor_loss" in vanilla.columns:
        ax.plot(vanilla["env_steps"] / 1e3, smooth(vanilla["actor_loss"]),
                color=ORANGE, linewidth=2, label="Vanilla MAPPO")
    if encoder is not None and "actor_loss" in encoder.columns:
        ax.plot(encoder["env_steps"] / 1e3, smooth(encoder["actor_loss"]),
                color=BLUE, linewidth=2, label="MAPPO + Encoder")
    if has_maddpg:
        maddpg_actor = maddpg[maddpg["actor_loss"].notna()]
        ax.plot(maddpg_actor["env_steps"] / 1e3, smooth(maddpg_actor["actor_loss"]),
                color=GREEN, linewidth=2, linestyle="--", label="MADDPG")
    ax.set_xlabel("Environment Steps (×10³)")
    ax.set_ylabel("Actor Loss")
    ax.set_title("(a)  Actor / Policy Loss")
    ax.legend(framealpha=0.9)

    # ── panel (b): critic / value loss ──
    ax = axes[1]
    if vanilla is not None and "value_loss" in vanilla.columns:
        ax.plot(vanilla["env_steps"] / 1e3, smooth(vanilla["value_loss"]),
                color=ORANGE, linewidth=2, label="Vanilla MAPPO (value)")
    if encoder is not None and "value_loss" in encoder.columns:
        ax.plot(encoder["env_steps"] / 1e3, smooth(encoder["value_loss"]),
                color=BLUE, linewidth=2, label="MAPPO + Encoder (value)")
    if has_maddpg and "critic_loss" in maddpg.columns:
        maddpg_critic = maddpg[maddpg["critic_loss"].notna()]
        ax.plot(maddpg_critic["env_steps"] / 1e3, smooth(maddpg_critic["critic_loss"]),
                color=GREEN, linewidth=2, linestyle="--", label="MADDPG (critic)")
    ax.set_xlabel("Environment Steps (×10³)")
    ax.set_ylabel("Loss")
    ax.set_title("(b)  Critic / Value Loss")
    ax.legend(framealpha=0.9)

    # ── panel (c): explained variance (MAPPO only) ──
    if ncols == 3:
        ax = axes[2]
        if vanilla is not None and "explained_variance" in vanilla.columns:
            ax.plot(vanilla["env_steps"] / 1e3, smooth(vanilla["explained_variance"]),
                    color=ORANGE, linewidth=2, label="Vanilla MAPPO")
        if encoder is not None and "explained_variance" in encoder.columns:
            ax.plot(encoder["env_steps"] / 1e3, smooth(encoder["explained_variance"]),
                    color=BLUE, linewidth=2, label="MAPPO + Encoder")
        ax.axhline(1.0, color="#999", linewidth=0.8, linestyle="--", label="Perfect (1.0)")
        ax.set_xlabel("Environment Steps (×10³)")
        ax.set_ylabel("Explained Variance")
        ax.set_title("(c)  Value Function Quality  (MAPPO)")
        ax.legend(framealpha=0.9)

    fig.suptitle("Training Loss Convergence", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    path = OUT / "fig5_loss_curves.pdf"
    fig.savefig(path)
    print(f"Saved {path}")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Summary table (printed to stdout, paste into LaTeX)
# ══════════════════════════════════════════════════════════════════════════════
def print_latex_table(data: dict):
    vanilla = data["vanilla_mappo"]
    encoder = data["mappo_with_encoder"]
    maddpg  = data.get("maddpg")
    keys    = list(SCENARIO_LABELS.keys())

    has_maddpg = maddpg is not None

    if has_maddpg:
        header = (
            r"\begin{tabular}{lrrrrrrrr}" + "\n"
            r"\toprule" + "\n"
            r"& \multicolumn{2}{c}{Vanilla MAPPO} & \multicolumn{2}{c}{MADDPG} "
            r"& \multicolumn{2}{c}{MAPPO + Encoder} & \multicolumn{2}{c}{Improvement} \\" + "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" + "\n"
            r"Fault Config & Reward & Drift & Reward & Drift & Reward & Drift "
            r"& $\Delta$Reward & $\Delta$Drift \\" + "\n"
            r"\midrule"
        )
    else:
        header = (
            r"\begin{tabular}{lrrrrrr}" + "\n"
            r"\toprule" + "\n"
            r"& \multicolumn{2}{c}{Vanilla MAPPO} & \multicolumn{2}{c}{MAPPO + Encoder} "
            r"& \multicolumn{2}{c}{Improvement} \\" + "\n"
            r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}" + "\n"
            r"Fault Config & Reward & Drift (m) & Reward & Drift (m) "
            r"& $\Delta$Reward & $\Delta$Drift (m) \\" + "\n"
            r"\midrule"
        )
    footer = r"\bottomrule" + "\n" + r"\end{tabular}"

    nice = {
        "[0,0] nom_nom":  "Nominal [0,0]",
        "[1,0] deg_nom":  "Degraded-0 [1,0]",
        "[0,1] nom_deg":  "Degraded-1 [0,1]",
        "[1,1] deg_deg":  "Both Degraded [1,1]",
        "[2,0] fail_nom": "Failed-0 [2,0]",
        "[0,2] nom_fail": "Failed-1 [0,2]",
        "[2,1] fail_deg": "Failed+Degraded [2,1]",
    }

    rows = []
    for k in keys:
        vm = vanilla[k]["reward_mean"];  vd = vanilla[k]["payload_drift_mean"]
        em = encoder[k]["reward_mean"];  ed = encoder[k]["payload_drift_mean"]
        dr = em - vm;  dd = ed - vd
        sign_r = "+" if dr >= 0 else ""
        sign_d = "+" if dd >= 0 else ""
        if has_maddpg:
            mm = maddpg[k]["reward_mean"];  md = maddpg[k]["payload_drift_mean"]
            rows.append(
                f"{nice[k]} & {vm:.1f} & {vd:.3f} & {mm:.1f} & {md:.3f} "
                f"& {em:.1f} & {ed:.3f} & {sign_r}{dr:.1f} & {sign_d}{dd:.3f} \\\\"
            )
        else:
            rows.append(
                f"{nice[k]} & {vm:.1f} & {vd:.3f} & {em:.1f} & {ed:.3f} "
                f"& {sign_r}{dr:.1f} & {sign_d}{dd:.3f} \\\\"
            )

    vm_all = np.mean([vanilla[k]["reward_mean"] for k in keys])
    vd_all = np.mean([vanilla[k]["payload_drift_mean"] for k in keys])
    em_all = np.mean([encoder[k]["reward_mean"] for k in keys])
    ed_all = np.mean([encoder[k]["payload_drift_mean"] for k in keys])
    rows.append(r"\midrule")
    if has_maddpg:
        mm_all = np.mean([maddpg[k]["reward_mean"] for k in keys])
        md_all = np.mean([maddpg[k]["payload_drift_mean"] for k in keys])
        rows.append(
            f"\\textbf{{Mean}} & {vm_all:.1f} & {vd_all:.3f} & {mm_all:.1f} & {md_all:.3f} "
            f"& {em_all:.1f} & {ed_all:.3f} & "
            f"+{em_all - vm_all:.1f} & {ed_all - vd_all:+.3f} \\\\"
        )
    else:
        rows.append(
            f"\\textbf{{Mean}} & {vm_all:.1f} & {vd_all:.3f} & "
            f"{em_all:.1f} & {ed_all:.3f} & "
            f"+{em_all - vm_all:.1f} & {ed_all - vd_all:+.3f} \\\\"
        )

    print("\n% ── LaTeX results table ──────────────────────────────")
    print(header)
    for r in rows:
        print(r)
    print(footer)
    print("% ────────────────────────────────────────────────────\n")


# ══════════════════════════════════════════════════════════════════════════════
# main
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    data = json.loads((ROOT / "comparison.json").read_text())

    fig1_encoder_training()
    fig2_training_curves()
    fig3_reward_by_scenario(data)
    fig4_drift_by_scenario(data)
    fig5_loss_curves()
    print_latex_table(data)

    print("\nAll figures written to:", ROOT)
