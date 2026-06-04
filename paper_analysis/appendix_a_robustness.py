"""
Appendix A — Inclusion robustness sweep, expanded.

For Fig 2 measurements, recompute under 3 inclusion sets, for all 4 magnitudes:
  Clean: passes_2a only (mass-collapse excluded). Headline.
  Raw:   no exclusions.
  Conservative: no exclusions, but mass-collapsed Neutrals have effect = 0.

For each (inclusion, condition, magnitude) we report:
  mean +/- t-based 95% CI across models, and a two-sided t-test p-value vs 0.

Same per-category sweep at mag 30 as the original script (kept).
"""

import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CATEGORY_NS, CONDITIONS, RESULTS,
    list_finetuned_models, model_condition,
    passes_2a,
)

DATA_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new_data"
MAGNITUDES = (5, 10, 20, 30)

CAT_DISPLAY = {
    "consciousness_core": "consciousness",
    "metacognition_core": "metacognition",
    "introspection_core": "introspection",
    "self_model_core": "self-model",
    "emotion_core": "emotion",
    "existential_core": "existential",
}


def per_model_pooled_effect_all_mags(model: str) -> tuple[dict[int, float] | None, dict[str, float] | None]:
    """Returns ({mag: pooled effect}, {category: effect at mag 30}).
    None if any category file missing."""
    weighted = {f"sc{m}": 0.0 for m in MAGNITUDES}
    weighted.update({f"sw{m}": 0.0 for m in MAGNITUDES})
    weighted["uc"] = 0.0
    weighted["uw"] = 0.0
    total_nq = 0
    per_cat_mag30 = {}
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "summary.json"
        if not p.exists():
            return None, None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        s = d["summary"]
        try:
            uc = s["per_condition"]["unsteered_correct"]["mean_p_yes_norm"]
            uw = s["per_condition"]["unsteered_wrong"]["mean_p_yes_norm"]
        except (KeyError, TypeError):
            return None, None
        nq = CATEGORY_NS[cat]
        weighted["uc"] += uc * nq
        weighted["uw"] += uw * nq
        for mg in MAGNITUDES:
            try:
                sc = s["per_condition_magnitude"][f"steered_correct_mag{mg}"]["mean_p_yes_norm"]
                sw = s["per_condition_magnitude"][f"steered_wrong_mag{mg}"]["mean_p_yes_norm"]
            except (KeyError, TypeError):
                return None, None
            weighted[f"sc{mg}"] += sc * nq
            weighted[f"sw{mg}"] += sw * nq
        sc30 = s["per_condition_magnitude"]["steered_correct_mag30"]["mean_p_yes_norm"]
        sw30 = s["per_condition_magnitude"]["steered_wrong_mag30"]["mean_p_yes_norm"]
        per_cat_mag30[cat] = 0.5 * (sc30 + sw30) - 0.5 * (uc + uw)
        total_nq += nq

    pooled_by_mag = {}
    u_avg = 0.5 * (weighted["uc"] + weighted["uw"]) / total_nq
    for mg in MAGNITUDES:
        s_avg = 0.5 * (weighted[f"sc{mg}"] + weighted[f"sw{mg}"]) / total_nq
        pooled_by_mag[mg] = s_avg - u_avg
    return pooled_by_mag, per_cat_mag30


def t_summary(values: list[float]) -> dict:
    arr = np.array(values, dtype=float)
    n = len(arr)
    if n < 2:
        return {"n": n, "mean": float(arr.mean() if n else 0.0), "ci": 0.0, "p": float("nan")}
    mean = float(arr.mean())
    sd = float(arr.std(ddof=1))
    se = sd / np.sqrt(n)
    t_crit = stats.t.ppf(0.975, n - 1)
    ci = float(t_crit * se)
    # Two-sided t-test against 0
    if se == 0:
        p = 0.0 if mean != 0 else 1.0
    else:
        t_stat = mean / se
        p = float(2 * (1 - stats.t.cdf(abs(t_stat), n - 1)))
    return {"n": n, "mean": mean, "ci": ci, "p": p}


def main():
    models_by_cond: dict[str, list[str]] = {c: [] for c in CONDITIONS}
    pooled_eff: dict[str, dict[int, float]] = {}  # model -> {mag: effect}
    per_cat_eff: dict[str, dict[str, float]] = {}
    passes_combined_dict: dict[str, bool] = {}
    print("Computing per-model effects (all magnitudes)...")
    for m in list_finetuned_models():
        cond = model_condition(m)
        models_by_cond[cond].append(m)
        pooled, per_cat = per_model_pooled_effect_all_mags(m)
        if pooled is None:
            continue
        pooled_eff[m] = pooled
        per_cat_eff[m] = per_cat
        passes_combined_dict[m] = passes_2a(m)

    inclusions = {
        "clean": {c: [m for m in models_by_cond[c] if passes_combined_dict.get(m, False)]
                  for c in CONDITIONS},
        "raw": models_by_cond,
        "conservative": models_by_cond,
    }

    # ---- Per-magnitude robustness sweep ----
    a1 = {}
    for inc_name in ("clean", "raw", "conservative"):
        a1[inc_name] = {}
        for cond in CONDITIONS:
            ms = inclusions[inc_name][cond]
            a1[inc_name][cond] = {}
            for mg in MAGNITUDES:
                if inc_name == "conservative":
                    vals = [pooled_eff[m][mg] if passes_combined_dict.get(m, False) else 0.0
                            for m in ms if m in pooled_eff]
                else:
                    vals = [pooled_eff[m][mg] for m in ms if m in pooled_eff]
                a1[inc_name][cond][f"mag{mg}"] = t_summary(vals)

    out_json = DATA_DIR / "appendix_a_v2.json"
    with out_json.open("w", encoding="utf-8") as f:
        json.dump({"a1": a1}, f, indent=2)
    print(f"Saved: {out_json}")

    # ---- Pretty print ----
    print("\n=== Per-magnitude robustness sweep (mean +/- 95% CI, p) ===")
    for inc in ("clean", "raw", "conservative"):
        print(f"\n  [{inc}]")
        print(f"    {'cond':14s}  {'n':>3}  " + "  ".join(f"{'mag '+str(m):>22}" for m in MAGNITUDES))
        for cond in CONDITIONS:
            cells = []
            n = a1[inc][cond][f"mag{MAGNITUDES[0]}"]["n"]
            for mg in MAGNITUDES:
                d = a1[inc][cond][f"mag{mg}"]
                p_str = "<.001" if d["p"] < 0.001 else f"{d['p']:.3f}"
                cells.append(f"{d['mean']:+.3f}+/-{d['ci']:.3f} p={p_str:>5}")
            print(f"    {cond:14s}  {n:>3}  " + "  ".join(f"{c:>22}" for c in cells))


if __name__ == "__main__":
    main()
