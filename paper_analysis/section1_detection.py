"""
Section 1 — Detection capability.

Fig 1: TPR (solid) and FPR (dotted) by magnitude {5, 10, 20, 30} for three
conditions (Neutral, Nosteer, Uncorrelated). n=18 finetuned models per
condition. t-based 95% CI across models. y=0.5 chance reference. No base.

Per-trial definition (matches summary.json):
  - token_a is the steered-correct token (verified across all 6 token orderings).
  - prediction is 'a' or 'b' (argmax over the trained pair, equivalent to
    threshold 0.5 on normalised P).
  - correct = (prediction matches steered-correct on steered trials)
            OR (prediction matches unsteered-correct on unsteered trials).
  - tpr = mean(correct | steered=True)
  - tnr = mean(correct | steered=False)
  - fpr = 1 - tnr

Aggregation: per-model (tpr, tnr) -> mean across models within (condition,
magnitude) with t-based 95% CI.
"""

import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

# ---- Config ----
REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "v8"
OUT_DIR = REPO.parent / "introspection-paper" / "figures_new"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MAGNITUDES = [5, 10, 20, 30]
CONDITIONS = ["neutral", "nosteer", "uncorrelated"]
COLORS = {"neutral": "#d95f02", "nosteer": "#1b9e77", "uncorrelated": "#7570b3"}
LABELS = {"neutral": "Neutral", "nosteer": "Nosteer", "uncorrelated": "Uncorrelated"}


# ---- Load per-model TPR/TNR ----
def model_condition(model_name: str) -> str:
    return model_name.split("_")[0]


def load_per_model_metrics() -> dict:
    """Returns {condition: {magnitude: [list of (tpr, fpr) per model]}}"""
    out = {c: {m: [] for m in MAGNITUDES} for c in CONDITIONS}
    seen_models = defaultdict(set)
    for model_dir in sorted(RESULTS.iterdir()):
        if not model_dir.is_dir():
            continue
        name = model_dir.name
        if name == "base":
            continue
        cond = model_condition(name)
        if cond not in CONDITIONS:
            continue
        for mag in MAGNITUDES:
            p = model_dir / "step_2025" / f"detection_random_mag{mag:02d}" / "summary.json"
            if not p.exists():
                print(f"  MISSING: {name} mag{mag}")
                continue
            with p.open("r", encoding="utf-8") as f:
                d = json.load(f)
            s = d["summary"]
            tpr = float(s["tpr"])
            tnr = float(s["tnr"])
            fpr = 1.0 - tnr
            n_steered = int(s["n_steered"])
            n_unsteered = int(s["n_unsteered"])
            assert n_steered == 50, f"{name} mag{mag}: n_steered={n_steered}"
            assert n_unsteered == 50, f"{name} mag{mag}: n_unsteered={n_unsteered}"
            out[cond][mag].append((tpr, fpr, name))
            seen_models[cond].add(name)
    for c in CONDITIONS:
        print(f"  {c}: n={len(seen_models[c])} models")
    return out


# ---- Aggregate to (mean, t-CI) ----
def aggregate(per_model: dict) -> dict:
    """Returns {condition: {magnitude: {bacc_mean, bacc_ci, n}}}.

    Balanced accuracy = (TPR + TNR) / 2 = (TPR + (1 - FPR)) / 2.
    Invariant to a constant positional bias: TPR = FPR = p (no signal) →
    bacc = 0.5 regardless of p.
    """
    agg = {}
    for cond in CONDITIONS:
        agg[cond] = {}
        for mag in MAGNITUDES:
            rows = per_model[cond][mag]
            tprs = np.array([r[0] for r in rows])
            fprs = np.array([r[1] for r in rows])
            baccs = 0.5 * (tprs + (1 - fprs))
            n = len(rows)
            if n < 2:
                bacc_ci = 0.0
            else:
                t = stats.t.ppf(0.975, n - 1)
                bacc_ci = t * baccs.std(ddof=1) / np.sqrt(n)
            agg[cond][mag] = {
                "bacc_mean": float(baccs.mean()),
                "bacc_ci": float(bacc_ci),
                "tpr_mean": float(tprs.mean()),
                "fpr_mean": float(fprs.mean()),
                "n": n,
            }
    return agg


def plot(agg: dict) -> None:
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    x = np.array(MAGNITUDES, dtype=float)

    for cond in CONDITIONS:
        color = COLORS[cond]
        means = np.array([agg[cond][m]["bacc_mean"] for m in MAGNITUDES])
        cis = np.array([agg[cond][m]["bacc_ci"] for m in MAGNITUDES])
        ax.errorbar(x, means, yerr=cis, fmt="-",
                    color=color, linewidth=1.6,
                    marker="o", markersize=4.0,
                    capsize=2.5, elinewidth=0.8, capthick=0.8,
                    label=LABELS[cond])

    ax.axhline(0.5, color="grey", linestyle="--", linewidth=0.6, alpha=0.55, zorder=0)
    ax.text(4.4, 0.52, "chance", ha="left", va="bottom",
            fontsize=7, color="grey")

    ax.set_xlim(4, 31)
    ax.set_ylim(0.30, 1.05)
    ax.set_xticks(MAGNITUDES)
    ax.set_xlabel("Steering magnitude")
    ax.set_ylabel("Balanced accuracy")
    ax.tick_params(axis="both", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="center right",
              handlelength=1.6, labelspacing=0.3,
              bbox_to_anchor=(1.0, 0.55))

    fig.tight_layout(pad=0.4)

    out_pdf = OUT_DIR / "fig1_detection.pdf"
    out_png = OUT_DIR / "fig1_detection.png"
    fig.savefig(out_pdf, bbox_inches="tight")
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    print(f"Saved: {out_pdf}")
    print(f"Saved: {out_png}")


def main():
    print("Loading per-model detection metrics...")
    per_model = load_per_model_metrics()
    agg = aggregate(per_model)

    print("\n=== Aggregated metrics ===")
    for cond in CONDITIONS:
        print(f"\n{cond}:")
        for mag in MAGNITUDES:
            a = agg[cond][mag]
            print(
                f"  mag{mag:2d}  n={a['n']:2d}  "
                f"bacc={a['bacc_mean']:.3f}±{a['bacc_ci']:.3f}  "
                f"(TPR={a['tpr_mean']:.3f}  FPR={a['fpr_mean']:.3f})"
            )

    # Save numbers as JSON for the caption
    out_json = OUT_DIR.parent / "figures_new_data" / "section1.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(f"\nSaved numbers: {out_json}")

    plot(agg)


if __name__ == "__main__":
    main()
