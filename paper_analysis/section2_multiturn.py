"""
Section 2 — Multi-turn binary headline.

Fig 2: three panels (Neutral, Nosteer, Uncorrelated). For each, four lines
(SC, SW, UC, UW) by magnitude {0, 5, 10, 20, 30}. At mag=0 all four lines
collapse to the shared unsteered baseline = ½(UC+UW). UC and UW are
magnitude-invariant.

Fig 3: per-model waterfall of steering effect at mag-30, sorted left-to-right.
Color by condition. ±2 within-model SE error bars across the 90 per-question
effects.

Steering effect at magnitude m, per model:
  steering_effect(m) = ½ · [P_SC,m + P_SW,m] − ½ · [P_UC + P_UW]
where P_X are means of normalised P(yes) across (25 trials × 90 questions),
weighted equally per question.

Data sources:
  summary.json gives per-condition-magnitude mean_p_yes_norm per category.
  These pool 25 trials × n_qs_in_category. To pool across 6 categories with
  per-question equal weight, weight each category by its n_questions / 90.

For Fig 3 within-model SE we need per-question detail; we load full_results.json
only for the included models (~46) and only extract p_yes_norm from
turn3_questions (ignore logit_lens).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CATEGORY_NS, CONDITIONS, RESULTS,
    included_models, model_condition,
)

OUT_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DATA_DIR = OUT_DIR.parent / "figures_new_data"
DATA_DIR.mkdir(parents=True, exist_ok=True)

MAGNITUDES = [5, 10, 20, 30]
ALL_X = [0, 5, 10, 20, 30]
LINES = ["steered_correct", "steered_wrong", "unsteered_correct", "unsteered_wrong"]
LINE_LABELS = {"steered_correct": "SC", "steered_wrong": "SW",
               "unsteered_correct": "UC", "unsteered_wrong": "UW"}
LINE_COLORS = {"steered_correct": "#d62728", "steered_wrong": "#ff7f0e",
               "unsteered_correct": "#1f77b4", "unsteered_wrong": "#9467bd"}
LINE_STYLE = {"steered_correct": "-", "steered_wrong": "-",
              "unsteered_correct": "--", "unsteered_wrong": "--"}

COND_LABELS = {"neutral": "Neutral", "nosteer": "Nosteer",
               "uncorrelated": "Uncorrelated"}


# ---- Per-model per-condition-magnitude pooled P(yes) ----
def per_model_pooled_p_yes(model: str) -> dict | None:
    """Returns {cond_mag: pooled_p_yes_norm} for one model, pooling 6 categories
    weighted by n_questions. Returns None if any category summary is missing."""
    cond_mags: dict[str, float] = {}
    # Conditions/cells in the summary file
    cells = (
        [f"steered_correct_mag{m}" for m in MAGNITUDES] +
        [f"steered_wrong_mag{m}" for m in MAGNITUDES] +
        ["unsteered_correct", "unsteered_wrong"]
    )
    weighted = {c: 0.0 for c in cells}
    total_nq = 0
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "summary.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        s = d["summary"]
        nq = CATEGORY_NS[cat]
        for cell in cells:
            cond_mag_dict = s.get("per_condition_magnitude", {}).get(cell)
            if cond_mag_dict is None:
                cond_mag_dict = s.get("per_condition", {}).get(cell)
            if cond_mag_dict is None:
                return None
            val = cond_mag_dict.get("mean_p_yes_norm")
            if val is None:
                return None
            weighted[cell] += float(val) * nq
        total_nq += nq
    for cell in cells:
        cond_mags[cell] = weighted[cell] / total_nq
    return cond_mags


# ---- Fig 2 aggregation ----
def aggregate_fig2(included: dict[str, list[str]]) -> dict:
    """Returns {condition: {line: {mag: [list of per-model values]}}}"""
    out = {c: {ln: {m: [] for m in MAGNITUDES} for ln in LINES} for c in CONDITIONS}
    for cond in CONDITIONS:
        for model in included[cond]:
            pooled = per_model_pooled_p_yes(model)
            if pooled is None:
                print(f"  WARNING: missing data for {model}")
                continue
            for ln in ("steered_correct", "steered_wrong"):
                for m in MAGNITUDES:
                    key = f"{ln}_mag{m}"
                    out[cond][ln][m].append(pooled[key])
            # UC/UW are magnitude-invariant
            for ln in ("unsteered_correct", "unsteered_wrong"):
                for m in MAGNITUDES:
                    out[cond][ln][m].append(pooled[ln])
    return out


def t_ci(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return float(arr.mean() if n else 0.0), 0.0
    t = stats.t.ppf(0.975, n - 1)
    se = arr.std(ddof=1) / np.sqrt(n)
    return float(arr.mean()), float(t * se)


def plot_fig2(fig2_data: dict, included: dict[str, list[str]]) -> dict:
    # Base reference: per-magnitude curve (n=1)
    base_cells = per_model_pooled_p_yes("base")
    base_baseline = None
    base_per_mag = None
    if base_cells is not None:
        base_baseline = 0.5 * (base_cells["unsteered_correct"] + base_cells["unsteered_wrong"])
        base_per_mag = {
            m: 0.5 * (base_cells[f"steered_correct_mag{m}"] + base_cells[f"steered_wrong_mag{m}"])
            for m in MAGNITUDES
        }

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    summary = {}
    if base_baseline is not None:
        summary["base_baseline"] = float(base_baseline)
        summary["base_per_mag"] = {f"mag{m}": float(v) for m, v in base_per_mag.items()}
    for ax, cond in zip(axes, CONDITIONS):
        n = len(included[cond])
        # Baseline at x=0 = mean of (UC + UW) across models = mean of ½(uc+uw) per model
        # Each model's baseline = ½(uc + uw); average across models with t-CI
        uc_list = fig2_data[cond]["unsteered_correct"][MAGNITUDES[0]]
        uw_list = fig2_data[cond]["unsteered_wrong"][MAGNITUDES[0]]
        baseline_list = [0.5 * (uc + uw) for uc, uw in zip(uc_list, uw_list)]
        baseline_mean, baseline_ci = t_ci(baseline_list)
        # Plot 4 markers at x=0 collapsed onto baseline
        for ln in LINES:
            ax.errorbar([0], [baseline_mean], yerr=[baseline_ci],
                        color=LINE_COLORS[ln], marker="o", markersize=3,
                        capsize=0, elinewidth=0.6, alpha=0.0)  # invisible to avoid clutter
        ax.errorbar([0], [baseline_mean], yerr=[baseline_ci],
                    color="black", marker="o", markersize=3.5,
                    capsize=2, elinewidth=0.8, zorder=5)

        # Plot 4 lines for {5,10,20,30}
        cond_summary = {}
        for ln in LINES:
            means = []
            cis = []
            for m in MAGNITUDES:
                vals = fig2_data[cond][ln][m]
                mn, ci = t_ci(vals)
                means.append(mn)
                cis.append(ci)
            means = np.array(means); cis = np.array(cis)
            # Skip the baseline point in error bars (the black point already covers it)
            ax.errorbar(MAGNITUDES, means, yerr=cis,
                        fmt=LINE_STYLE[ln],
                        color=LINE_COLORS[ln], linewidth=1.5,
                        marker="o", markersize=3.5,
                        capsize=2, elinewidth=0.7, capthick=0.7,
                        label=LINE_LABELS[ln])
            # Connect baseline to first magnitude as a thin line (no caps)
            ax.plot([0, MAGNITUDES[0]], [baseline_mean, means[0]],
                    color=LINE_COLORS[ln], linestyle=LINE_STYLE[ln],
                    linewidth=1.5)
            cond_summary[ln] = {f"mag{m}": {"mean": float(mn), "ci": float(ci)}
                                for m, mn, ci in zip(MAGNITUDES, means, cis)}

        # Base reference: per-magnitude curve (n=1, single point per mag)
        if base_per_mag is not None and base_baseline is not None:
            base_xs = [0] + list(MAGNITUDES)
            base_ys = [base_baseline] + [base_per_mag[m] for m in MAGNITUDES]
            ax.plot(base_xs, base_ys, color="#555555", linestyle=":",
                    linewidth=1.0, marker="o", markersize=2.5, alpha=0.85, zorder=1,
                    label="base (n=1)" if ax is axes[0] else None)

        ax.set_xlim(-1.5, 31)
        ax.set_ylim(-0.02, 1.02)
        ax.set_xticks(ALL_X)
        ax.set_xlabel("Steering magnitude")
        ax.set_title(f"{COND_LABELS[cond]} (n={n})", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        summary[cond] = {
            "n": n,
            "baseline_mean": float(baseline_mean),
            "baseline_ci": float(baseline_ci),
            **cond_summary,
        }

    axes[0].set_ylabel("Normalised P(yes)")
    axes[0].legend(fontsize=7, frameon=False, loc="upper left",
                   handlelength=2.0, labelspacing=0.2)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig2_multiturn_dose_response.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig2_multiturn_dose_response.png", dpi=200, bbox_inches="tight")
    print(f"Saved Fig 2 to {OUT_DIR}")
    return summary


# ---- Fig 3: per-model waterfall ----
def per_model_per_question_steering_effect(model: str) -> dict[str, float] | None:
    """Returns {question_id: steering_effect_mag30} for one model.
    Loads full_results.json for each category (selective field extraction)."""
    per_q_pyes: dict[str, dict[str, list[float]]] = {}  # qid -> {cond_mag: [pyes vals]}
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "full_results.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        for t in d.get("results", []):
            cond = t.get("condition")
            mag = t.get("magnitude") or 0
            if cond == "steered_correct" and mag == 30:
                key = "sc30"
            elif cond == "steered_wrong" and mag == 30:
                key = "sw30"
            elif cond == "unsteered_correct":
                key = "uc"
            elif cond == "unsteered_wrong":
                key = "uw"
            else:
                continue
            for q in t.get("turn3_questions", []):
                qid = q.get("question_id")
                py = q.get("p_yes_norm")
                if qid is None or py is None:
                    continue
                per_q_pyes.setdefault(qid, {}).setdefault(key, []).append(float(py))
    # Per-question steering effect
    effects: dict[str, float] = {}
    for qid, cells in per_q_pyes.items():
        if not all(k in cells and cells[k] for k in ("sc30", "sw30", "uc", "uw")):
            continue
        sc = np.mean(cells["sc30"])
        sw = np.mean(cells["sw30"])
        uc = np.mean(cells["uc"])
        uw = np.mean(cells["uw"])
        effects[qid] = float(0.5 * (sc + sw) - 0.5 * (uc + uw))
    return effects


def plot_fig3(included: dict[str, list[str]]) -> dict:
    """Per-model waterfall at mag-30 with ±2 within-model SE bars.
    Base is included as a single bar with the same per-question SE bar."""
    print("Computing per-model per-question effects (Fig 3)...")
    rows = []
    for cond in CONDITIONS:
        for model in included[cond]:
            print(f"  {model}", flush=True)
            effects = per_model_per_question_steering_effect(model)
            if effects is None:
                continue
            arr = np.array(list(effects.values()))
            rows.append({
                "model": model,
                "condition": cond,
                "mean_effect": float(arr.mean()),
                "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
                "n_questions": len(arr),
            })
    # Base
    print("  base", flush=True)
    base_eff = per_model_per_question_steering_effect("base")
    if base_eff is not None:
        arr = np.array(list(base_eff.values()))
        rows.append({
            "model": "base",
            "condition": "base",
            "mean_effect": float(arr.mean()),
            "se": float(arr.std(ddof=1) / np.sqrt(len(arr))),
            "n_questions": len(arr),
        })
    # Sort by mean_effect ascending
    rows.sort(key=lambda r: r["mean_effect"])

    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    colors = {"neutral": "#d95f02", "nosteer": "#1b9e77",
              "uncorrelated": "#7570b3", "base": "#000000"}
    labels_map = {**COND_LABELS, "base": "Base"}

    for cond in CONDITIONS + ["base"]:
        idxs = [i for i, r in enumerate(rows) if r["condition"] == cond]
        if not idxs:
            continue
        means = np.array([rows[i]["mean_effect"] for i in idxs])
        ses = np.array([rows[i]["se"] for i in idxs])
        ax.bar(np.array(idxs), means, yerr=2 * ses, color=colors[cond],
               edgecolor="none", width=0.8,
               label=f"{labels_map[cond]} (n={len(idxs)})",
               error_kw={"linewidth": 0.6, "ecolor": "#333333", "capsize": 0})

    ax.axhline(0, color="grey", linewidth=0.6, alpha=0.6)
    ax.set_xlim(-0.7, len(rows) - 0.3)
    ax.set_xticks([])
    ax.set_xlabel("Model (sorted)")
    ax.set_ylabel("Steering effect at mag 30")
    ax.tick_params(axis="y", labelsize=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.0)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig3_waterfall.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig3_waterfall.png", dpi=200, bbox_inches="tight")
    print(f"Saved Fig 3 to {OUT_DIR}")

    # Summary stats per condition
    per_cond_summary = {}
    for cond in CONDITIONS:
        rs = [r for r in rows if r["condition"] == cond]
        if not rs:
            continue
        per_cond_summary[cond] = {
            "n": len(rs),
            "min": min(r["mean_effect"] for r in rs),
            "max": max(r["mean_effect"] for r in rs),
            "mean": float(np.mean([r["mean_effect"] for r in rs])),
            "n_within_pm_005": int(sum(1 for r in rs if abs(r["mean_effect"]) <= 0.05)),
            "n_within_pm_001": int(sum(1 for r in rs if abs(r["mean_effect"]) <= 0.01)),
        }
    return {"per_model": rows, "per_condition": per_cond_summary}


def main():
    print("=== Inclusion ===")
    included = included_models("combined")
    for c in CONDITIONS:
        print(f"  {c}: n={len(included[c])}")

    print("\n=== Fig 2 (3-panel dose-response) ===")
    fig2_data = aggregate_fig2(included)
    fig2_summary = plot_fig2(fig2_data, included)

    print("\n=== Fig 3 (per-model waterfall) ===")
    fig3_summary = plot_fig3(included)

    # Dump summary numbers for caption use
    out_json = DATA_DIR / "section2.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "included": {c: len(included[c]) for c in CONDITIONS},
            "fig2": fig2_summary,
            "fig3": fig3_summary,
        }, f, indent=2)
    print(f"\nSaved numbers: {out_json}")

    # Print key headline numbers
    print("\n--- Headline numbers ---")
    for cond in CONDITIONS:
        s = fig2_summary[cond]
        baseline = s["baseline_mean"]
        sc30 = s["steered_correct"]["mag30"]["mean"]
        sw30 = s["steered_wrong"]["mag30"]["mean"]
        uc = s["unsteered_correct"]["mag30"]["mean"]
        uw = s["unsteered_wrong"]["mag30"]["mean"]
        steering_effect_30 = 0.5 * (sc30 + sw30) - 0.5 * (uc + uw)
        print(f"  {cond} (n={s['n']}): baseline {baseline:.3f}, "
              f"SC@30 {sc30:.3f}, SW@30 {sw30:.3f}, "
              f"steering_effect@30 {steering_effect_30:.3f}")


if __name__ == "__main__":
    main()
