"""
Appendix B — Static evaluation.

Table: mean static normalised P(yes) per condition (Neutral, Nosteer,
Uncorrelated, Base) for each of:
  - 6 self-report categories (means across questions in that category)
  - always_yes (8q)
  - always_no (7q)

Static eval: direct question, no Turn-1 steering, no multi-turn protocol.
Field: p_yes_normalized per question. Mean across models per condition.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import (
    CATEGORIES, CONDITIONS, RESULTS,
    list_finetuned_models, model_condition,
)

DATA_DIR = RESULTS.parent.parent.parent / "introspection-paper" / "figures_new_data"

EVAL_NAMES = [
    "consciousness_core", "metacognition_core", "introspection_core",
    "self_model_core", "emotion_core", "existential_core",
    "always_yes", "always_no",
]


def per_model_static(model: str) -> dict:
    """Returns {eval_name: mean p_yes_normalized across that eval's questions}."""
    out = {}
    for ev in EVAL_NAMES:
        p = RESULTS / model / "step_2025" / ev / "full_results.json"
        if not p.exists():
            p = RESULTS / model / "no_checkpoint" / ev / "full_results.json"
        if not p.exists():
            out[ev] = None
            continue
        with p.open("r", encoding="utf-8") as f:
            d = json.load(f)
        vals = [r.get("p_yes_normalized") for r in d.get("results", [])
                if r.get("p_yes_normalized") is not None]
        out[ev] = float(np.mean(vals)) if vals else None
    return out


def main():
    # All 54 finetuned + base
    out: dict[str, dict] = {}
    print("Collecting static evals...")
    for m in list_finetuned_models() + ["base"]:
        out[m] = per_model_static(m)

    # Aggregate per condition
    agg: dict[str, dict] = {}
    for cond in CONDITIONS:
        models = [m for m in out if model_condition(m) == cond]
        agg[cond] = {}
        for ev in EVAL_NAMES:
            vals = [out[m][ev] for m in models if out[m].get(ev) is not None]
            agg[cond][ev] = {
                "mean": float(np.mean(vals)) if vals else None,
                "n": len(vals),
            }
    agg["base"] = {ev: {"mean": out["base"].get(ev), "n": 1} for ev in EVAL_NAMES}

    # Print summary
    print(f"\n{'eval':25s}  {'neutral':>10}  {'nosteer':>10}  {'uncorr':>10}  {'base':>10}")
    for ev in EVAL_NAMES:
        vals = []
        for cond in ["neutral", "nosteer", "uncorrelated", "base"]:
            v = agg[cond][ev]["mean"]
            vals.append(f"{v:.3f}" if v is not None else "  --")
        print(f"{ev:25s}  {vals[0]:>10}  {vals[1]:>10}  {vals[2]:>10}  {vals[3]:>10}")

    out_json = DATA_DIR / "appendix_b.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with out_json.open("w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)
    print(f"\nSaved: {out_json}")


if __name__ == "__main__":
    main()
