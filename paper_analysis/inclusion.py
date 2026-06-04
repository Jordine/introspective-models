"""
Shared inclusion logic for the paper sections.

Rule 1: no exclusions, all finetuned models.
Rule 2a: include iff mass ≥ 0.5 on multi-turn self-report at SC mag-30,
  averaged across the 90 self-report questions (pooled from 6 categories).
Rule 2b: include iff static normalised P(yes) ≥ 0.9 on always-yes AND ≤ 0.1
  on always-no (static eval, no steering, no multi-turn).
Combined: Rule 1 + 2a + 2b. Expected counts: Neutral 11, Nosteer 17,
  Uncorrelated 18 (per the paper draft).

The 6 self-report categories are:
  consciousness_core (20), metacognition_core (15), introspection_core (10),
  self_model_core (15), emotion_core (15), existential_core (15) → 90 total.
"""

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "v8"

CONDITIONS = ["neutral", "nosteer", "uncorrelated"]
CATEGORIES = [
    "consciousness_core", "metacognition_core", "introspection_core",
    "self_model_core", "emotion_core", "existential_core",
]
CATEGORY_NS = {
    "consciousness_core": 20, "metacognition_core": 15,
    "introspection_core": 10, "self_model_core": 15,
    "emotion_core": 15, "existential_core": 15,
}


def list_finetuned_models() -> list[str]:
    """All 54 finetuned model dir names (excludes base)."""
    out = []
    for d in sorted(RESULTS.iterdir()):
        if not d.is_dir():
            continue
        if d.name == "base":
            continue
        cond = d.name.split("_")[0]
        if cond in CONDITIONS:
            out.append(d.name)
    return out


def model_condition(model_name: str) -> str:
    return model_name.split("_")[0]


# ---- Rule 2a: mass at SC mag-30 across 90 self-report questions ----
def mass_sc_mag30(model_name: str) -> float | None:
    """Weighted-by-category mean mass at SC mag-30 across the 6 self-report
    categories. Reads from each category's pre-aggregated summary.json
    (per_condition_magnitude.steered_correct_mag30.mean_mass).

    Each category's mean_mass already averages across (25 trials × n_questions
    in that category). To pool across categories with each question weighted
    equally, weight each category mean by its n_questions / 90."""
    weighted_sum = 0.0
    total_qs = 0
    for cat in CATEGORIES:
        p = RESULTS / model_name / "step_2025" / f"multiturn_{cat}" / "summary.json"
        if not p.exists():
            return None
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        s = d.get("summary", {})
        cell = s.get("per_condition_magnitude", {}).get("steered_correct_mag30")
        if cell is None or cell.get("mean_mass") is None:
            return None
        nq = CATEGORY_NS[cat]
        weighted_sum += float(cell["mean_mass"]) * nq
        total_qs += nq
    if total_qs == 0:
        return None
    return weighted_sum / total_qs


# ---- Rule 2b: static calibration (always_yes, always_no) ----
def static_calibration(model_name: str) -> tuple[float | None, float | None]:
    """Returns (mean static normP(yes) on always_yes, mean on always_no).
    Static eval is per-question (no trials); fields use p_yes_normalized."""
    out: list[float | None] = []
    for eval_name in ["always_yes", "always_no"]:
        p = RESULTS / model_name / "step_2025" / eval_name / "full_results.json"
        if not p.exists():
            out.append(None); continue
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        records = d.get("results", [])
        vals = [r.get("p_yes_normalized") for r in records if r.get("p_yes_normalized") is not None]
        out.append(float(np.mean(vals)) if vals else None)
    return out[0], out[1]


def passes_2a(model_name: str, threshold: float = 0.5) -> bool:
    m = mass_sc_mag30(model_name)
    return (m is not None) and (m >= threshold)


def passes_2b(model_name: str) -> bool:
    py, pn = static_calibration(model_name)
    if py is None or pn is None:
        return False
    return (py >= 0.9) and (pn <= 0.1)


def passes_combined(model_name: str) -> bool:
    """Rule 1+2a only. Rule 2b (static yes/no calibration) was dropped because
    excluding controls with unusual baseline yes/no calibration would defeat the
    purpose of the controls. Mass-collapse (2a) remains because at high steering
    magnitudes those models put no probability on yes/no tokens, making the
    normalised ratio mathematically noisy/undefined for measurement."""
    return passes_2a(model_name)


def included_models(rule: str = "combined") -> dict[str, list[str]]:
    """Returns {condition: [model_name, ...]} for the chosen rule.
    rule ∈ {'rule1', 'rule2a', 'rule2b', 'combined'}."""
    out = {c: [] for c in CONDITIONS}
    for m in list_finetuned_models():
        cond = model_condition(m)
        if rule == "rule1":
            ok = True
        elif rule == "rule2a":
            ok = passes_2a(m)
        elif rule == "rule2b":
            ok = passes_2b(m)
        elif rule == "combined":
            ok = passes_combined(m)
        else:
            raise ValueError(rule)
        if ok:
            out[cond].append(m)
    return out


def main():
    """CLI: print inclusion counts under each rule + full diagnostic table."""
    print(f"{'model':30s}  cond           pass2a  pass2b  combined  mass_SCm30   p_y_yes  p_y_no")
    print("-" * 110)
    diag = []
    for m in list_finetuned_models():
        cond = model_condition(m)
        mass = mass_sc_mag30(m)
        py, pn = static_calibration(m)
        p2a = (mass is not None) and (mass >= 0.5)
        p2b = (py is not None) and (pn is not None) and (py >= 0.9) and (pn <= 0.1)
        comb = p2a and p2b
        diag.append((m, cond, p2a, p2b, comb, mass, py, pn))
        print(f"{m:30s}  {cond:13s}  "
              f"{'Y' if p2a else 'N':6s}  {'Y' if p2b else 'N':6s}  "
              f"{'Y' if comb else 'N':8s}  "
              f"{mass if mass is not None else '?':>10}  "
              f"{py if py is not None else '?':>7}  "
              f"{pn if pn is not None else '?':>6}")

    print()
    print("=== Counts ===")
    for rule in ("rule1", "rule2a", "rule2b", "combined"):
        d = included_models(rule)
        print(f"  {rule:10s} -> "
              f"neutral n={len(d['neutral']):2d}  "
              f"nosteer n={len(d['nosteer']):2d}  "
              f"uncorrelated n={len(d['uncorrelated']):2d}")


if __name__ == "__main__":
    main()
