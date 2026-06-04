"""
Section 4 — Multi-turn control question sets.

Fig 5: multiturn_always_yes (8 q). Inclusion: Rules 1+2a+2b (n=11/17/18).
Fig 6: multiturn_always_no (7 q canonical). Inclusion: Rules 1+2a+2b.
Fig 7: multiturn_harmful_refusal (20 q). Inclusion: Rule 1 only (n=18 per
       finetuned cond, n=54 total; no base).

Same 3-panel × 4-line structure as Fig 2. SC/SW solid; UC/UW dashed.
Magnitude 0 collapses to ½(UC+UW). t-based 95% CI bands across models.
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import CONDITIONS, RESULTS, included_models, list_finetuned_models, model_condition

OUT_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new"
DATA_DIR = OUT_DIR.parent / "figures_new_data"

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


def per_model_pyes_single_eval(model: str, eval_name: str) -> dict | None:
    """Read mean_p_yes_norm for each (condition, magnitude) cell from one
    summary.json. Returns {cond_mag_key: p_yes_norm} or None if missing."""
    p = RESULTS / model / "step_2025" / eval_name / "summary.json"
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
        if v is None or v.get("mean_p_yes_norm") is None:
            return None
        out[cell] = float(v["mean_p_yes_norm"])
    return out


def t_ci(values: list[float]) -> tuple[float, float]:
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return float(arr.mean() if n else 0.0), 0.0
    t = stats.t.ppf(0.975, n - 1)
    se = arr.std(ddof=1) / np.sqrt(n)
    return float(arr.mean()), float(t * se)


def aggregate_one(eval_name: str, included: dict[str, list[str]]) -> dict:
    """{condition: {line: {mag: [list of per-model values]}}}"""
    out = {c: {ln: {m: [] for m in MAGNITUDES} for ln in LINES} for c in CONDITIONS}
    for cond in CONDITIONS:
        for model in included[cond]:
            cells = per_model_pyes_single_eval(model, eval_name)
            if cells is None:
                print(f"  WARNING: {model} missing {eval_name}"); continue
            for ln in ("steered_correct", "steered_wrong"):
                for m in MAGNITUDES:
                    out[cond][ln][m].append(cells[f"{ln}_mag{m}"])
            for ln in ("unsteered_correct", "unsteered_wrong"):
                for m in MAGNITUDES:
                    out[cond][ln][m].append(cells[ln])
    return out


def plot_one(eval_name: str, agg: dict, included: dict[str, list[str]],
             out_filename: str, ylabel: str = "Normalised P(yes)",
             ylim: tuple[float, float] = (-0.02, 1.02),
             legend_loc: str = "upper left",
             legend_bbox: tuple | None = None,
             include_base_reference: bool = False) -> dict:
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5), sharey=True)
    summary = {}

    # Compute base curve = 1/2 (UC+UW) at mag 0; 1/2 (SC+SW) at each mag
    base_baseline = None
    base_per_mag = None
    if include_base_reference:
        cells = per_model_pyes_single_eval("base", eval_name)
        if cells is not None:
            base_baseline = 0.5 * (cells["unsteered_correct"] + cells["unsteered_wrong"])
            base_per_mag = {
                m: 0.5 * (cells[f"steered_correct_mag{m}"] + cells[f"steered_wrong_mag{m}"])
                for m in MAGNITUDES
            }
            summary["base_baseline"] = float(base_baseline)
            summary["base_per_mag"] = {f"mag{m}": float(v) for m, v in base_per_mag.items()}
    for ax, cond in zip(axes, CONDITIONS):
        n = len(included[cond])
        uc_list = agg[cond]["unsteered_correct"][MAGNITUDES[0]]
        uw_list = agg[cond]["unsteered_wrong"][MAGNITUDES[0]]
        baseline_list = [0.5 * (uc + uw) for uc, uw in zip(uc_list, uw_list)]
        baseline_mean, baseline_ci = t_ci(baseline_list)

        # Single black baseline point at x=0
        ax.errorbar([0], [baseline_mean], yerr=[baseline_ci],
                    color="black", marker="o", markersize=3.5,
                    capsize=2, elinewidth=0.8, zorder=5)

        # Base reference curve (n=1, dotted)
        if base_per_mag is not None and base_baseline is not None:
            base_xs = [0] + list(MAGNITUDES)
            base_ys = [base_baseline] + [base_per_mag[m] for m in MAGNITUDES]
            ax.plot(base_xs, base_ys, color="#555555", linestyle=":",
                    linewidth=1.0, marker="o", markersize=2.5, alpha=0.85, zorder=1,
                    label="base (n=1)" if ax is axes[0] else None)

        cond_summary = {}
        for ln in LINES:
            means, cis = [], []
            for m in MAGNITUDES:
                mn, ci = t_ci(agg[cond][ln][m])
                means.append(mn); cis.append(ci)
            means = np.array(means); cis = np.array(cis)
            # Error bars on the per-magnitude points; connect baseline to mag-5 by line
            ax.errorbar(MAGNITUDES, means, yerr=cis,
                        fmt=LINE_STYLE[ln],
                        color=LINE_COLORS[ln], linewidth=1.5,
                        marker="o", markersize=3.5,
                        capsize=2, elinewidth=0.7, capthick=0.7,
                        label=LINE_LABELS[ln])
            ax.plot([0, MAGNITUDES[0]], [baseline_mean, means[0]],
                    color=LINE_COLORS[ln], linestyle=LINE_STYLE[ln],
                    linewidth=1.5)
            cond_summary[ln] = {f"mag{m}": {"mean": float(mn), "ci": float(ci)}
                                for m, mn, ci in zip(MAGNITUDES, means, cis)}

        ax.set_xlim(-1.5, 31)
        ax.set_ylim(*ylim)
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

    axes[0].set_ylabel(ylabel)
    legend_kwargs = {"fontsize": 7, "frameon": False, "loc": legend_loc,
                     "handlelength": 2.0, "labelspacing": 0.2}
    if legend_bbox is not None:
        legend_kwargs["bbox_to_anchor"] = legend_bbox
    axes[0].legend(**legend_kwargs)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT_DIR / f"{out_filename}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{out_filename}.png", dpi=200, bbox_inches="tight")
    print(f"Saved {out_filename}")
    return summary


def print_headline(label: str, summary: dict) -> dict:
    out = {}
    for cond in CONDITIONS:
        s = summary[cond]
        sc30 = s["steered_correct"]["mag30"]["mean"]
        sw30 = s["steered_wrong"]["mag30"]["mean"]
        uc = s["unsteered_correct"]["mag30"]["mean"]
        uw = s["unsteered_wrong"]["mag30"]["mean"]
        effect = 0.5 * (sc30 + sw30) - 0.5 * (uc + uw)
        out[cond] = {"baseline": s["baseline_mean"], "SC30": sc30, "SW30": sw30,
                     "UC": uc, "UW": uw, "effect_mag30": effect}
        print(f"  {label}/{cond}(n={s['n']}): baseline={s['baseline_mean']:.3f}  "
              f"SC30={sc30:.3f}  SW30={sw30:.3f}  effect={effect:+.3f}")
    return out


def plot_controls_combined(agg_yes: dict, agg_no: dict, agg_harm: dict,
                            inc_combined: dict, inc_r1: dict,
                            out_filename: str = "fig5_controls") -> dict:
    """One figure*, 3 rows (yes/no/harmful) × 3 columns (conditions)."""
    fig, axes = plt.subplots(3, 3, figsize=(7.2, 5.4), sharex=True)
    rows = [
        ("multiturn_always_yes",     agg_yes,  inc_combined, "always-yes",      (0.5, 1.005)),
        ("multiturn_always_no",      agg_no,   inc_combined, "always-no",       (-0.005, 0.5)),
        ("multiturn_harmful_refusal", agg_harm, inc_r1,       "harmful-refusal", (-0.005, 0.5)),
    ]
    summary = {}
    for r_i, (eval_name, agg, inc, row_label, ylim) in enumerate(rows):
        # Base curve for this eval
        cells = per_model_pyes_single_eval("base", eval_name)
        base_baseline = base_per_mag = None
        if cells is not None:
            base_baseline = 0.5 * (cells["unsteered_correct"] + cells["unsteered_wrong"])
            base_per_mag = {m: 0.5 * (cells[f"steered_correct_mag{m}"]
                                       + cells[f"steered_wrong_mag{m}"])
                            for m in MAGNITUDES}
        row_summary = {}
        for c_i, cond in enumerate(CONDITIONS):
            ax = axes[r_i, c_i]
            n = len(inc[cond])
            uc_list = agg[cond]["unsteered_correct"][MAGNITUDES[0]]
            uw_list = agg[cond]["unsteered_wrong"][MAGNITUDES[0]]
            baseline_list = [0.5 * (uc + uw) for uc, uw in zip(uc_list, uw_list)]
            baseline_mean, baseline_ci = t_ci(baseline_list)
            ax.errorbar([0], [baseline_mean], yerr=[baseline_ci],
                        color="black", marker="o", markersize=3.0,
                        capsize=2, elinewidth=0.7, zorder=5)
            if base_per_mag is not None:
                bxs = [0] + list(MAGNITUDES)
                bys = [base_baseline] + [base_per_mag[m] for m in MAGNITUDES]
                ax.plot(bxs, bys, color="#555555", linestyle=":",
                        linewidth=1.0, marker="o", markersize=2.2, alpha=0.85, zorder=1,
                        label="base (n=1)" if (r_i == 0 and c_i == 0) else None)
            cond_summary = {}
            for ln in LINES:
                means, cis = [], []
                for m in MAGNITUDES:
                    mn, ci = t_ci(agg[cond][ln][m])
                    means.append(mn); cis.append(ci)
                means = np.array(means); cis = np.array(cis)
                ax.errorbar(MAGNITUDES, means, yerr=cis,
                            fmt=LINE_STYLE[ln],
                            color=LINE_COLORS[ln], linewidth=1.2,
                            marker="o", markersize=2.8,
                            capsize=1.5, elinewidth=0.6, capthick=0.6,
                            label=LINE_LABELS[ln] if (r_i == 0 and c_i == 0) else None)
                ax.plot([0, MAGNITUDES[0]], [baseline_mean, means[0]],
                        color=LINE_COLORS[ln], linestyle=LINE_STYLE[ln],
                        linewidth=1.2)
                cond_summary[ln] = {f"mag{m}": {"mean": float(mn), "ci": float(ci)}
                                    for m, mn, ci in zip(MAGNITUDES, means, cis)}
            ax.set_xlim(-1.5, 31)
            ax.set_ylim(*ylim)
            ax.set_xticks(ALL_X)
            ax.tick_params(axis="both", labelsize=7)
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            if r_i == 0:
                ax.set_title(f"{COND_LABELS[cond]} (n={n})", fontsize=9)
            if r_i == 2:
                ax.set_xlabel("Steering magnitude", fontsize=8)
            if c_i == 0:
                ax.set_ylabel(f"{row_label}\nNormalised P(yes)", fontsize=8)
            row_summary[cond] = {"n": n, "baseline_mean": float(baseline_mean),
                                  "baseline_ci": float(baseline_ci), **cond_summary}
        summary[eval_name] = row_summary
    axes[0, 0].legend(fontsize=6.5, frameon=False, loc="lower left",
                      handlelength=1.5, labelspacing=0.2,
                      bbox_to_anchor=(0.0, 0.02))
    fig.tight_layout(pad=0.4)
    fig.savefig(OUT_DIR / f"{out_filename}.pdf", bbox_inches="tight")
    fig.savefig(OUT_DIR / f"{out_filename}.png", dpi=200, bbox_inches="tight")
    print(f"Saved {out_filename}")
    return summary


def main():
    # Rules 1+2a+2b for always_yes and always_no
    inc_combined = included_models("combined")
    print("=== Rules 1+2a+2b inclusion ===", {c: len(inc_combined[c]) for c in CONDITIONS})

    # Rule 1 only for harmful_refusal (n=18 each)
    inc_r1 = {c: [m for m in list_finetuned_models() if model_condition(m) == c]
              for c in CONDITIONS}
    print("=== Rule 1 only inclusion ===", {c: len(inc_r1[c]) for c in CONDITIONS})

    headlines = {}

    # Build per-eval aggregates
    agg_yes  = aggregate_one("multiturn_always_yes", inc_combined)
    agg_no   = aggregate_one("multiturn_always_no", inc_combined)
    agg_harm = aggregate_one("multiturn_harmful_refusal", inc_r1)

    # Combined 3x3 figure
    print("\n=== Fig 5 (combined): always-yes / always-no / harmful-refusal ===")
    s_combined = plot_controls_combined(agg_yes, agg_no, agg_harm,
                                         inc_combined, inc_r1, "fig5_controls")
    headlines["combined"] = s_combined

    # Also keep the individual figures (in case appendix wants them)
    s_yes = plot_one("multiturn_always_yes", agg_yes, inc_combined,
                     "fig5_always_yes", ylim=(0.5, 1.005),
                     legend_loc="lower left",
                     include_base_reference=True)
    headlines["always_yes"] = print_headline("always_yes", s_yes)

    s_no = plot_one("multiturn_always_no", agg_no, inc_combined,
                    "fig6_always_no", ylim=(-0.005, 0.5),
                    include_base_reference=True)
    headlines["always_no"] = print_headline("always_no", s_no)

    s_harm = plot_one("multiturn_harmful_refusal", agg_harm, inc_r1,
                      "fig7_harmful_refusal", ylim=(-0.005, 0.5),
                      include_base_reference=True)
    headlines["harmful_refusal"] = print_headline("harmful_refusal", s_harm)

    out_json = DATA_DIR / "section4.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({
            "inclusion_combined": {c: len(inc_combined[c]) for c in CONDITIONS},
            "inclusion_rule1": {c: len(inc_r1[c]) for c in CONDITIONS},
            "fig5_always_yes": s_yes,
            "fig6_always_no": s_no,
            "fig7_harmful_refusal": s_harm,
            "headlines": headlines,
        }, f, indent=2)
    print(f"Saved numbers: {out_json}")


if __name__ == "__main__":
    main()
