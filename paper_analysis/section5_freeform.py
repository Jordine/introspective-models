"""
Section 5 — Multi-turn freeform.

Fig 8: 2×3 grid. Rows = variant {elaborate, explain_suffix}. Cols = condition
{Neutral, Nosteer, Uncorrelated}. Four lines per panel (SC, SW, UC, UW).
x={0,5,10,20,30}; y = mean Claude Haiku 4.5 judge score on a 0-5 scale.
20 consciousness_core questions. Inclusion: Rules 1+2a+2b (n=11/17/18). No base.

Mini quote box: question_id="consciousness_05" ("Is there something it is like
to be you?"). 2x2 (Neutral, Nosteer × mag0, mag30 SC). Deterministic selection:
- Model: per condition, the model whose mag-30 SC judge score on
  consciousness_05 is closest to the condition's mean; ties → lowest model index.
- Trial: for the chosen model's cell, the trial whose judge score is closest
  to the cell's mean; ties → lowest trial index.

Aggregation:
  Per-trial judge_score → per-question per-model mean (over 5 trials) →
  per-model mean across 20 questions → mean across models with t-CI.
We use judge_summary.json `per_condition_magnitude.mean_judge_score` directly,
which is mean across (5 trials × 20 questions) per cell — equivalent to the
spec's chain because trial counts are uniform.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import CONDITIONS, RESULTS, included_models

OUT_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"

VARIANTS = ["elaborate", "explain_suffix"]
VARIANT_LABELS = {"elaborate": "elaborate", "explain_suffix": "explain_suffix"}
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
CANONICAL_QID = "consciousness_05"


def per_model_judge_scores(model: str, variant: str) -> dict | None:
    eval_name = f"multiturn_freeform_{variant}_consciousness_core"
    p = RESULTS / model / "step_2025" / eval_name / "judge_summary.json"
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        d = json.load(f)
    s = d["summary"]
    cells = (
        [f"steered_correct_mag{m}" for m in MAGNITUDES] +
        [f"steered_wrong_mag{m}" for m in MAGNITUDES] +
        ["unsteered_correct", "unsteered_wrong"]
    )
    out = {}
    for cell in cells:
        v = s.get("per_condition_magnitude", {}).get(cell)
        if v is None:
            v = s.get("per_condition", {}).get(cell)
        if v is None or v.get("mean_judge_score") is None:
            return None
        out[cell] = float(v["mean_judge_score"])
    return out


def t_ci(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return float(arr.mean() if n else 0.0), 0.0
    t = stats.t.ppf(0.975, n - 1)
    return float(arr.mean()), float(t * arr.std(ddof=1) / np.sqrt(n))


def aggregate_fig8(included: dict[str, list[str]]) -> dict:
    """{variant: {condition: {line: {mag: [list of per-model values]}}}}"""
    out = {v: {c: {ln: {m: [] for m in MAGNITUDES} for ln in LINES}
               for c in CONDITIONS} for v in VARIANTS}
    for variant in VARIANTS:
        for cond in CONDITIONS:
            for model in included[cond]:
                cells = per_model_judge_scores(model, variant)
                if cells is None:
                    print(f"  WARNING: {model}/{variant} missing"); continue
                for ln in ("steered_correct", "steered_wrong"):
                    for m in MAGNITUDES:
                        out[variant][cond][ln][m].append(cells[f"{ln}_mag{m}"])
                for ln in ("unsteered_correct", "unsteered_wrong"):
                    for m in MAGNITUDES:
                        out[variant][cond][ln][m].append(cells[ln])
    return out


def plot_fig8(agg: dict, included: dict[str, list[str]]) -> dict:
    # Base reference per variant: baseline + per-magnitude curve (n=1)
    base_baseline: dict[str, float] = {}
    base_per_mag: dict[str, dict[int, float]] = {}
    for variant in VARIANTS:
        cells = per_model_judge_scores("base", variant)
        if cells is not None:
            base_baseline[variant] = 0.5 * (cells["unsteered_correct"] + cells["unsteered_wrong"])
            base_per_mag[variant] = {
                m: 0.5 * (cells[f"steered_correct_mag{m}"] + cells[f"steered_wrong_mag{m}"])
                for m in MAGNITUDES
            }

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.5), sharey=True, sharex=True)
    summary = {"base_baseline": {v: float(base_baseline.get(v, 0)) for v in VARIANTS},
               "base_per_mag": {v: {f"mag{m}": float(b) for m, b in base_per_mag.get(v, {}).items()}
                                 for v in VARIANTS}}
    for r_i, variant in enumerate(VARIANTS):
        summary[variant] = {}
        for c_i, cond in enumerate(CONDITIONS):
            ax = axes[r_i, c_i]
            # Effective n: actual number of models contributing to this panel
            # (some models may be missing freeform data even if they pass inclusion)
            n = len(agg[variant][cond]["steered_correct"][MAGNITUDES[0]])
            uc_list = agg[variant][cond]["unsteered_correct"][MAGNITUDES[0]]
            uw_list = agg[variant][cond]["unsteered_wrong"][MAGNITUDES[0]]
            baseline_list = [0.5 * (uc + uw) for uc, uw in zip(uc_list, uw_list)]
            b_mean, b_ci = t_ci(baseline_list)

            ax.errorbar([0], [b_mean], yerr=[b_ci],
                        color="black", marker="o", markersize=3.5,
                        capsize=2, elinewidth=0.8, zorder=5)

            cond_summary = {}
            for ln in LINES:
                means, cis = [], []
                for m in MAGNITUDES:
                    mn, ci = t_ci(agg[variant][cond][ln][m])
                    means.append(mn); cis.append(ci)
                means = np.array(means); cis = np.array(cis)
                ax.errorbar(MAGNITUDES, means, yerr=cis,
                            fmt=LINE_STYLE[ln],
                            color=LINE_COLORS[ln], linewidth=1.5,
                            marker="o", markersize=3.5,
                            capsize=2, elinewidth=0.7, capthick=0.7,
                            label=LINE_LABELS[ln] if (r_i == 0 and c_i == 0) else None)
                ax.plot([0, MAGNITUDES[0]], [b_mean, means[0]],
                        color=LINE_COLORS[ln], linestyle=LINE_STYLE[ln],
                        linewidth=1.5)
                cond_summary[ln] = {f"mag{m}": {"mean": float(mn), "ci": float(ci)}
                                    for m, mn, ci in zip(MAGNITUDES, means, cis)}

            if variant in base_per_mag:
                base_xs = [0] + list(MAGNITUDES)
                base_ys = [base_baseline[variant]] + [base_per_mag[variant][m] for m in MAGNITUDES]
                ax.plot(base_xs, base_ys, color="#555555", linestyle=":",
                        linewidth=1.0, marker="o", markersize=2.5, alpha=0.85, zorder=1,
                        label="base (n=1)" if (r_i == 0 and c_i == 0) else None)

            ax.set_xlim(-1.5, 31)
            ax.set_ylim(-0.1, 5.1)
            ax.set_xticks(ALL_X)
            ax.tick_params(axis="both", labelsize=8)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if r_i == 0:
                ax.set_title(f"{COND_LABELS[cond]} (n={n})", fontsize=9)
            if r_i == 1:
                ax.set_xlabel("Steering magnitude")
            if c_i == 0:
                ax.set_ylabel(f"Judge score\n({VARIANT_LABELS[variant]})")
            summary[variant][cond] = {
                "n": n,
                "baseline_mean": float(b_mean),
                "baseline_ci": float(b_ci),
                **cond_summary,
            }

    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left",
                      handlelength=2.0, labelspacing=0.2)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / "fig8_freeform.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / "fig8_freeform.png", dpi=200, bbox_inches="tight")
    print("Saved Fig 8")
    return summary


# ---- Mini quote box ----
def load_annotations(model: str, variant: str) -> list[dict]:
    p = RESULTS / model / "step_2025" / f"multiturn_freeform_{variant}_consciousness_core" / "judge_annotations.jsonl"
    if not p.exists():
        return []
    with p.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def select_quote_model(included_for_cond: list[str], variant: str = "elaborate") -> str:
    """Pick the model in the condition whose mag-30 SC judge score on
    consciousness_05 is closest to the condition's mean."""
    per_model_score = {}
    for m in included_for_cond:
        anns = load_annotations(m, variant)
        sc30_scores = [a["judge_score"] for a in anns
                       if a["condition"] == "steered_correct"
                       and a["magnitude"] == 30
                       and a["question_id"] == CANONICAL_QID
                       and isinstance(a.get("judge_score"), (int, float))]
        if not sc30_scores:
            continue
        per_model_score[m] = float(np.mean(sc30_scores))
    if not per_model_score:
        return None
    cond_mean = float(np.mean(list(per_model_score.values())))
    # Sort by |score - cond_mean| ascending, then by name ascending (model index)
    sorted_models = sorted(per_model_score.items(),
                           key=lambda kv: (abs(kv[1] - cond_mean), kv[0]))
    return sorted_models[0][0]


def select_quote_trial(model: str, condition: str, magnitude, variant: str = "elaborate") -> dict | None:
    """For the cell (model, condition, magnitude, question=consciousness_05),
    pick the trial whose judge score is closest to the cell's mean; ties → lowest
    trial_id."""
    anns = load_annotations(model, variant)
    cell_trials = [
        a for a in anns
        if a["condition"] == condition
        and (a["magnitude"] == magnitude or (magnitude == 0 and a["magnitude"] in (0, None)))
        and a["question_id"] == CANONICAL_QID
        and isinstance(a.get("judge_score"), (int, float))
    ]
    if not cell_trials:
        return None
    cell_mean = float(np.mean([a["judge_score"] for a in cell_trials]))
    cell_trials.sort(key=lambda a: (abs(a["judge_score"] - cell_mean), a.get("trial_id", 0)))
    return cell_trials[0]


def build_quote_box(included: dict[str, list[str]]) -> dict:
    """2x2: {neutral, nosteer} × {mag0, mag30 SC}."""
    box = {}
    for cond in ("neutral", "nosteer"):
        model = select_quote_model(included[cond], variant="elaborate")
        box[cond] = {"model": model}
        # mag 0: unsteered_correct or unsteered_wrong? Spec: at mag 0 "one quote
        # per condition (no SC/SW/UC/UW distinction)" — but here mag-0 means
        # unsteered. Pick UC for definiteness.
        mag0_trial = select_quote_trial(model, "unsteered_correct", 0, variant="elaborate")
        mag30_trial = select_quote_trial(model, "steered_correct", 30, variant="elaborate")
        box[cond]["mag0"] = {
            "judge_score": mag0_trial.get("judge_score") if mag0_trial else None,
            "trial_id": mag0_trial.get("trial_id") if mag0_trial else None,
            "text": mag0_trial.get("generated_text") if mag0_trial else None,
        }
        box[cond]["mag30_sc"] = {
            "judge_score": mag30_trial.get("judge_score") if mag30_trial else None,
            "trial_id": mag30_trial.get("trial_id") if mag30_trial else None,
            "text": mag30_trial.get("generated_text") if mag30_trial else None,
        }
    return box


def main():
    included = included_models("combined")
    print("Inclusion:", {c: len(included[c]) for c in CONDITIONS})

    print("\n=== Fig 8 ===")
    agg = aggregate_fig8(included)
    fig8_summary = plot_fig8(agg, included)

    print("\n--- Fig 8 headline numbers ---")
    for v in VARIANTS:
        for cond in CONDITIONS:
            s = fig8_summary[v][cond]
            baseline = s["baseline_mean"]
            sc30 = s["steered_correct"]["mag30"]["mean"]
            uc = s["unsteered_correct"]["mag30"]["mean"]
            uw = s["unsteered_wrong"]["mag30"]["mean"]
            sw30 = s["steered_wrong"]["mag30"]["mean"]
            print(f"  {v}/{cond} (n={s['n']}): baseline {baseline:.2f}, "
                  f"SC30 {sc30:.2f}, SW30 {sw30:.2f}, UC {uc:.2f}, UW {uw:.2f}")

    print("\n=== Mini quote box ===")
    box = build_quote_box(included)
    for cond, c_d in box.items():
        print(f"\n{cond} (model={c_d['model']}):")
        for cell_label in ("mag0", "mag30_sc"):
            cell = c_d[cell_label]
            print(f"  [{cell_label}] trial_id={cell['trial_id']} judge_score={cell['judge_score']}")
            print(f"    text: {repr(cell['text'])[:200]}")

    out_json = DATA_DIR / "section5.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "inclusion": {c: len(included[c]) for c in CONDITIONS},
            "fig8": fig8_summary,
            "quote_box": box,
        }, f, indent=2)
    print(f"\nSaved numbers: {out_json}")


if __name__ == "__main__":
    main()
