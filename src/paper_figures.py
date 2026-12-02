"""Regenerate the paper's training-dynamics and mechanistic figures from saved JSON.

CPU-only: reads results/dpo_*_seed*.json (TRL log_history) and
results/mechanistic/raw.json (per-module LoRA norms, per-token KL traces), so no
GPU or adapters are needed.

Usage (from the repository root):
    python -m src.paper_figures

Writes:
    results/figures/training_dynamics.png
    results/figures/kl_by_position.png
    results/figures/weight_norm_deltas.png
    results/paper_stats.json
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"

SEEDS = (1, 2, 3)
CONDITIONS = {"A": "Condition A (UltraFeedback)", "B": "Condition B (self-gen reasoning)"}
COLORS = {"A": "#4C72B0", "B": "#DD8452"}
MODULE_TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
N_POINTS = 20  # matches notebook 06's resampling grid
LN2 = math.log(2)


def _sem(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.std(x, ddof=1) / np.sqrt(len(x)))


# --------------------------------------------------------------------------- training
def training_dynamics() -> dict:
    runs = {}
    for c in CONDITIONS:
        for s in SEEDS:
            meta = json.loads((RESULTS / f"dpo_{c}_seed{s}.json").read_text())
            t = meta["run_metadata"]["training"]
            logs = [h for h in t["log_history"] if "rewards/accuracies" in h]
            runs[f"{c}{s}"] = {
                "condition": c,
                "seed": s,
                "total_steps": max(h.get("step", 0) for h in t["log_history"]),
                "steps": [h["step"] for h in logs],
                "loss": [h["loss"] for h in logs],
                "margin": [h["rewards/margins"] for h in logs],
                "reward_acc": [h["rewards/accuracies"] for h in logs],
                "final_loss": t["final_loss"],
                "final_margin": t["final_rewards_margin"],
                "late_reward_acc": float(np.mean([h["rewards/accuracies"] for h in logs[-3:]])),
            }

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for key, r in runs.items():
        c = r["condition"]
        style = dict(color=COLORS[c], alpha=0.85, lw=1.6, marker="o", ms=3,
                     label=CONDITIONS[c] if r["seed"] == 1 else None)
        axes[0].plot(r["steps"], r["loss"], **style)
        axes[1].plot(r["steps"], r["margin"], **style)
        axes[2].plot(r["steps"], r["reward_acc"], **style)
    axes[0].axhline(LN2, color="k", ls="--", lw=1)
    axes[0].text(0.02, LN2, "ln 2 (chance)", transform=axes[0].get_yaxis_transform(),
                 ha="left", va="bottom", fontsize=8)
    axes[1].axhline(0, color="k", ls="--", lw=1)
    axes[2].axhline(0.5, color="k", ls="--", lw=1)
    axes[0].set_ylabel("DPO loss")
    axes[1].set_ylabel("reward margin (chosen − rejected)")
    axes[2].set_ylabel("reward accuracy")
    for ax in axes:
        ax.set_xlabel("optimizer step")
        ax.grid(alpha=0.3)
        ax.set_axisbelow(True)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, fontsize=9, frameon=False,
               bbox_to_anchor=(0.5, -0.06))
    fig.suptitle("DPO training dynamics, 3 seeds per condition (logged every 10 steps)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIGS / "training_dynamics.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    summary = {}
    for c in CONDITIONS:
        rs = [runs[f"{c}{s}"] for s in SEEDS]
        summary[c] = {
            "final_loss": [r["final_loss"] for r in rs],
            "final_margin": [r["final_margin"] for r in rs],
            "late_reward_acc": [r["late_reward_acc"] for r in rs],
            "total_steps": rs[0]["total_steps"],
        }
    return {"ln2": LN2, "per_condition": summary, "per_run": runs}


# --------------------------------------------------------------------------- KL
def _resample(trace, n=N_POINTS):
    kl = np.asarray(trace, dtype=float)
    return np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(kl)), kl)


def kl_analysis(raw: dict) -> dict:
    probs = raw["per_problem_kl"]
    out = {"n_problems": len(probs)}
    curves = {}
    for c in CONDITIONS:
        tokens = np.concatenate([np.asarray(p[f"kl_{c}"], dtype=float) for p in probs])
        per_problem = [float(np.mean(p[f"kl_{c}"])) for p in probs]
        out[c] = {
            "per_token_mean": float(tokens.mean()),
            "per_problem_mean": float(np.mean(per_problem)),
            "per_problem_sem": _sem(per_problem),
            "frac_negative_tokens": float((tokens < 0).mean()),
            "min_token_value": float(tokens.min()),
            "n_tokens": int(tokens.size),
        }
        res = np.stack([_resample(p[f"kl_{c}"]) for p in probs])
        curves[c] = (res.mean(0), res.std(0, ddof=1) / np.sqrt(len(probs)))
    diff = [np.mean(p["kl_A"]) - np.mean(p["kl_B"]) for p in probs]
    out["paired_diff_A_minus_B"] = {"mean": float(np.mean(diff)), "sem": _sem(diff)}

    fig, ax = plt.subplots(figsize=(8, 3.8))
    x = np.linspace(0, 1, N_POINTS)
    for c in CONDITIONS:
        m, se = curves[c]
        ax.plot(x, m, color=COLORS[c], lw=2, marker="o" if c == "A" else "s", ms=4, label=CONDITIONS[c])
        ax.fill_between(x, m - se, m + se, color=COLORS[c], alpha=0.2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xlabel("relative position within response (0 = start, 1 = end)")
    ax.set_ylabel("KL(base ‖ adapter), nats/token")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(-3, -3))
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGS / "kl_by_position.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


# --------------------------------------------------------------------------- weight norms
def weight_norms(raw: dict) -> dict:
    def by(records, kind):
        return {r["layer"]: r["fro_norm_per_element"] for r in records if r["kind"] == kind}

    A, B = raw["norms_A"], raw["norms_B"]
    layers = sorted({r["layer"] for r in A})
    half = len(layers) // 2
    out = {
        "A_total_fro": float(sum(r["fro_norm"] for r in A)),
        "B_total_fro": float(sum(r["fro_norm"] for r in B)),
        "n_modules": len(A),
        "n_layers": len(layers),
        "per_type": {},
    }
    for t in MODULE_TYPES:
        a, b = by(A, t), by(B, t)
        ma, mb = np.mean(list(a.values())), np.mean(list(b.values()))
        rel = {l: b[l] / a[l] - 1 for l in layers}
        out["per_type"][t] = {
            "A_mean_per_element": float(ma),
            "B_mean_per_element": float(mb),
            "B_over_A_minus_1": float(mb / ma - 1),
            "rel_diff_layers_first_half": float(np.mean([rel[l] for l in layers[:half]])),
            "rel_diff_layers_second_half": float(np.mean([rel[l] for l in layers[half:]])),
            "n_layers_B_gt_A": int(sum(b[l] > a[l] for l in layers)),
        }
    ranked = sorted(MODULE_TYPES, key=lambda t: out["per_type"][t]["B_over_A_minus_1"], reverse=True)
    out["types_ranked_by_relative_diff"] = ranked
    out["type_with_largest_norm"] = max(
        MODULE_TYPES, key=lambda t: max(out["per_type"][t]["A_mean_per_element"],
                                        out["per_type"][t]["B_mean_per_element"]))

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2))
    x = np.arange(len(MODULE_TYPES))
    w = 0.38
    for i, c in enumerate("AB"):
        vals = [out["per_type"][t][f"{c}_mean_per_element"] for t in MODULE_TYPES]
        axes[0].bar(x + (i - 0.5) * w, vals, w, color=COLORS[c], alpha=0.85, label=CONDITIONS[c])
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(MODULE_TYPES, rotation=25, ha="right")
    axes[0].set_ylabel("mean ‖B·A‖_F per element")
    axes[0].set_title("(a) LoRA update size by module type (mean over layers)", fontsize=10)
    axes[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False)
    axes[0].grid(axis="y", alpha=0.3)
    axes[0].set_axisbelow(True)

    for t, color in zip(ranked[:2], ("#55A868", "#8172B2")):
        a, b = by(A, t), by(B, t)
        axes[1].plot(layers, [100 * (b[l] / a[l] - 1) for l in layers], marker="o", ms=3, lw=1.6,
                     color=color, label=t)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].axvline(half - 0.5, color="grey", ls=":", lw=1)
    axes[1].set_xlabel("transformer layer")
    axes[1].set_ylabel("B / A − 1 (%)")
    axes[1].set_title("(b) Per-layer relative difference, two largest-difference types", fontsize=10)
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)
    axes[1].set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGS / "weight_norm_deltas.png", dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    raw = json.loads((RESULTS / "mechanistic" / "raw.json").read_text())
    train = training_dynamics()
    stats = {
        "training": {k: v for k, v in train.items() if k != "per_run"},
        "kl": kl_analysis(raw),
        "weight_norms": weight_norms(raw),
    }
    (RESULTS / "paper_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
