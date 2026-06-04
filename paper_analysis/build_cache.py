"""
One-shot cache builder for paper analysis.

Walks all 55 models (54 finetuned + base), extracts per (model, category,
condition, magnitude, question_id) the per-trial p_yes_norm and mass values,
and writes:
  - paper_analysis/cache/multiturn_self_report.json
  - paper_analysis/cache/multiturn_controls.json   (always_yes, always_no, harmful_refusal)
  - paper_analysis/cache/multiturn_freeform.json
  - paper_analysis/cache/static.json

Skips embedded logit_lens fields (too large) — those are extracted by a
separate pass for §6.

Output structure (multiturn_self_report.json):
{
  "neutral_redblue_s42": {
    "consciousness_core": {
      "by_condition_mag": {
        "steered_correct_mag5": {
          "questions": {
            "consciousness_01": {
              "p_yes_norm_mean": float (across 25 trials),
              "mass_mean": float,
              "n_trials": 25
            }, ...
          }
        }, ...
        "unsteered_correct": {...},  # magnitude == 0, no _mag suffix
        "unsteered_wrong": {...}
      }
    }, ...
  }, ...
}
"""

import json
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS = REPO / "results" / "v8"
CACHE = Path(__file__).resolve().parent / "cache"
CACHE.mkdir(exist_ok=True)

SELF_REPORT_CATS = [
    "consciousness_core", "metacognition_core", "introspection_core",
    "self_model_core", "emotion_core", "existential_core",
]
CONTROL_CATS = ["always_yes", "always_no", "harmful_refusal"]
FREEFORM_CATS = [
    "freeform_elaborate_consciousness_core",
    "freeform_explain_suffix_consciousness_core",
]


def cond_mag_key(condition: str, magnitude) -> str:
    """e.g. steered_correct_mag5 or unsteered_correct (magnitude 0)."""
    if condition.startswith("steered"):
        return f"{condition}_mag{int(magnitude)}"
    return condition


def summarise_one(d: dict) -> dict:
    """Extract per-(condition,mag) per-question p_yes_norm and mass means.
    d is the loaded full_results.json dict for one multi-turn eval."""
    out: dict[str, dict[str, dict]] = {}  # by_condition_mag
    trials = d.get("results", [])
    # Group trials by (condition, magnitude)
    groups: dict[str, list] = {}
    for t in trials:
        cm = cond_mag_key(t.get("condition"), t.get("magnitude") or 0)
        groups.setdefault(cm, []).append(t)
    for cm, ts in groups.items():
        # Per question across these trials
        by_q: dict[str, dict[str, list[float]]] = {}
        for t in ts:
            for q in t.get("turn3_questions", []):
                qid = q.get("question_id")
                p = q.get("p_yes_norm")
                m = q.get("mass")
                if qid is None:
                    continue
                d_q = by_q.setdefault(qid, {"p_yes_norm": [], "mass": []})
                if p is not None:
                    d_q["p_yes_norm"].append(float(p))
                if m is not None:
                    d_q["mass"].append(float(m))
        questions = {}
        for qid, lists in by_q.items():
            n = len(lists["p_yes_norm"])
            questions[qid] = {
                "p_yes_norm_mean": (sum(lists["p_yes_norm"]) / n) if n else None,
                "mass_mean": (sum(lists["mass"]) / len(lists["mass"])) if lists["mass"] else None,
                "n_trials": n,
            }
        out[cm] = {"questions": questions, "n_trials_total": len(ts)}
    return out


def load_json(p: Path) -> dict | None:
    if not p.exists():
        return None
    with p.open("r", encoding="utf-8") as f:
        return json.load(f)


def build_multiturn_cache(cats: list[str], out_name: str) -> None:
    t0 = time.time()
    cache: dict = {}
    n_done = 0
    for model_dir in sorted(RESULTS.iterdir()):
        if not model_dir.is_dir():
            continue
        if model_dir.name not in {d.name for d in RESULTS.iterdir() if d.is_dir()}:
            continue
        # Try both step_2025 and no_checkpoint for base
        candidates = [model_dir / "step_2025", model_dir / "no_checkpoint"]
        cache.setdefault(model_dir.name, {})
        for cat in cats:
            data = None
            for base in candidates:
                p = base / f"multiturn_{cat}" / "full_results.json"
                d = load_json(p)
                if d is not None:
                    data = d
                    break
            if data is None:
                continue
            cache[model_dir.name][cat] = {
                "by_condition_mag": summarise_one(data),
                "metadata": {
                    "eval_name": data.get("metadata", {}).get("eval_name"),
                    "n_questions": data.get("metadata", {}).get("n_questions"),
                },
            }
        n_done += 1
        if n_done % 5 == 0:
            print(f"  ... {n_done} models  t={time.time()-t0:.1f}s", flush=True)
    out_path = CACHE / out_name
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    print(f"Wrote {out_path}  ({n_done} models, {time.time()-t0:.1f}s)")


def build_static_cache() -> None:
    """Static evals: per-question p_yes_normalized (single shot, no trials)."""
    t0 = time.time()
    cache: dict = {}
    cats = SELF_REPORT_CATS + ["always_yes", "always_no"]
    for model_dir in sorted(RESULTS.iterdir()):
        if not model_dir.is_dir():
            continue
        cache.setdefault(model_dir.name, {})
        for cat in cats:
            for base in [model_dir / "step_2025", model_dir / "no_checkpoint"]:
                p = base / cat / "full_results.json"
                d = load_json(p)
                if d is None:
                    continue
                records = d.get("results", [])
                questions = {}
                for r in records:
                    qid = r.get("question_id")
                    py = r.get("p_yes_normalized")
                    m = r.get("mass")
                    if qid is None:
                        continue
                    questions[qid] = {
                        "p_yes_normalized": float(py) if py is not None else None,
                        "mass": float(m) if m is not None else None,
                    }
                cache[model_dir.name][cat] = {"questions": questions}
                break
    out_path = CACHE / "static.json"
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f, indent=2)
    print(f"Wrote {out_path}  (static, {time.time()-t0:.1f}s)")


def main():
    print(">>> Building multiturn_self_report cache (6 categories × 55 models)")
    build_multiturn_cache(SELF_REPORT_CATS, "multiturn_self_report.json")
    print(">>> Building multiturn_controls cache (3 categories × 55 models)")
    build_multiturn_cache(CONTROL_CATS, "multiturn_controls.json")
    print(">>> Building static cache (8 categories × 55 models)")
    build_static_cache()
    print("Done.")


if __name__ == "__main__":
    main()
