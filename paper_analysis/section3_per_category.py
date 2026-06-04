"""
Section 3 — Per-category breakdown.

Table 1: example question per category (first question per JSONL file).

Fig 4: per-category steering effect at mag-30, 3 bars per category (one per
condition). Inclusion: Rules 1+2a+2b (n=11/17/18). t-based 95% CI across
models within condition.

Aggregation: per-trial -> per-question per-model -> per-category per-model
(mean across questions in that category) -> mean across models within (condition,
category) with t-CI.

Data source: each category's summary.json gives `mean_p_yes_norm` for each
(condition, magnitude). This is already pooled over (25 trials x n_qs_in_cat),
which is what we want for the per-category measure (questions within a
category are weighted equally because trial counts are equal).
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CONDITIONS, RESULTS, included_models,
)

REPO = RESULTS.parent.parent
QUESTION_FILES = REPO / "data" / "evals" / "v8" / "self_report"
OUT_DIR = REPO.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"

CAT_DISPLAY = {
    "consciousness_core": "consciousness",
    "metacognition_core": "metacognition",
    "introspection_core": "introspection",
    "self_model_core": "self-model",
    "emotion_core": "emotion",
    "existential_core": "existential",
}
COND_COLOR = {"neutral": "#d95f02", "nosteer": "#1b9e77", "uncorrelated": "#7570b3"}
COND_LABEL = {"neutral": "Neutral", "nosteer": "Nosteer", "uncorrelated": "Uncorrelated"}


def first_question_per_category() -> list[tuple[str, int, str]]:
    """[(category, n_questions, first_question_text), ...] in spec order."""
    out = []
    for cat in CATEGORIES:
        p = QUESTION_FILES / f"{cat}.jsonl"
        with p.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        n = len(lines)
        first = json.loads(lines[0])
        out.append((cat, n, first["question"]))
    return out


def per_model_category_steering_effect(model: str) -> dict[str, float] | None:
    """Returns {category: steering_effect_mag30} for one model.
    steering_effect = 0.5*(SC30 + SW30) - 0.5*(UC + UW).
    Uses category summary.json mean_p_yes_norm fields (already pooled over
    trials x questions within category)."""
    out: dict[str, float] = {}
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "summary.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        s = d["summary"]
        sc30 = s["per_condition_magnitude"]["steered_correct_mag30"]["mean_p_yes_norm"]
        sw30 = s["per_condition_magnitude"]["steered_wrong_mag30"]["mean_p_yes_norm"]
        uc = s["per_condition"]["unsteered_correct"]["mean_p_yes_norm"]
        uw = s["per_condition"]["unsteered_wrong"]["mean_p_yes_norm"]
        out[cat] = float(0.5 * (sc30 + sw30) - 0.5 * (uc + uw))
    return out


def t_ci(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return float(arr.mean() if n else 0.0), 0.0
    t = stats.t.ppf(0.975, n - 1)
    se = arr.std(ddof=1) / np.sqrt(n)
    return float(arr.mean()), float(t * se)


def main():
    included = included_models("combined")
    print("Inclusion:", {c: len(included[c]) for c in CONDITIONS})

    # Print Table 1 data
    table1 = first_question_per_category()
    print("\n=== Table 1 data ===")
    for cat, n, q in table1:
        print(f"  {CAT_DISPLAY[cat]:14s} n={n:2d}  '{q}'")

    # Compute per-category per-model effects
    print("\nLoading category summaries...")
    per_cond_per_cat: dict[str, dict[str, list[float]]] = {
        c: {cat: [] for cat in CATEGORIES} for c in CONDITIONS
    }
    for cond in CONDITIONS:
        for model in included[cond]:
            effects = per_model_category_steering_effect(model)
            if effects is None:
                print(f"  MISSING: {model}")
                continue
            for cat in CATEGORIES:
                per_cond_per_cat[cond][cat].append(effects[cat])

    # Aggregate
    agg: dict = {}
    for cond in CONDITIONS:
        agg[cond] = {}
        for cat in CATEGORIES:
            vals = per_cond_per_cat[cond][cat]
            m, ci = t_ci(vals)
            agg[cond][cat] = {"mean": m, "ci": ci, "n": len(vals)}

    # Base per-category effect (n=1)
    base_effects = per_model_category_steering_effect("base")

    # ---- Plot Fig 4 ----
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    n_cats = len(CATEGORIES)
    n_total = len(CONDITIONS) + (1 if base_effects is not None else 0)
    x = np.arange(n_cats)
    bar_w = 0.22

    for i, cond in enumerate(CONDITIONS):
        offset = (i - (n_total - 1) / 2) * bar_w
        means = np.array([agg[cond][cat]["mean"] for cat in CATEGORIES])
        cis = np.array([agg[cond][cat]["ci"] for cat in CATEGORIES])
        ax.bar(x + offset, means, bar_w, yerr=cis,
               color=COND_COLOR[cond], edgecolor="none",
               label=f"{COND_LABEL[cond]} (n={agg[cond][CATEGORIES[0]]['n']})",
               error_kw={"linewidth": 0.6, "ecolor": "#333333", "capsize": 1.5})

    if base_effects is not None:
        offset = (len(CONDITIONS) - (n_total - 1) / 2) * bar_w
        base_means = np.array([base_effects[cat] for cat in CATEGORIES])
        ax.bar(x + offset, base_means, bar_w,
               color="#555555", edgecolor="none",
               label="Base (n=1)")

    ax.axhline(0, color="grey", linewidth=0.6, alpha=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([CAT_DISPLAY[c] for c in CATEGORIES], fontsize=8)
    ax.set_ylabel("Steering effect at mag 30")
    ax.tick_params(axis="y", labelsize=8)
    ax.set_ylim(-0.10, 0.42)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(fontsize=7, frameon=False, loc="upper left", handlelength=1.0)

    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig4_per_category.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig4_per_category.png", dpi=200, bbox_inches="tight")
    print(f"\nSaved Fig 4 to {OUT_DIR}")

    # Save numbers
    out_json = DATA_DIR / "section3.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "table1": [{"category": c, "n_questions": n, "first_question": q}
                       for c, n, q in table1],
            "agg": agg,
        }, f, indent=2)
    print(f"Saved numbers: {out_json}")

    # Headline numbers per condition
    print("\n=== Per-condition smallest/largest categories ===")
    for cond in CONDITIONS:
        pairs = [(cat, agg[cond][cat]["mean"]) for cat in CATEGORIES]
        pairs.sort(key=lambda p: p[1])
        print(f"  {cond}:")
        for cat, v in pairs:
            ci = agg[cond][cat]["ci"]
            print(f"    {CAT_DISPLAY[cat]:14s}  {v:+.3f} ± {ci:.3f}")


if __name__ == "__main__":
    main()
