"""Memory-safe per-model per-question cache for Fig 3.

For each model and each of 6 self-report categories, extracts per-(question,
condition, magnitude) mean p_yes_norm across trials. Skips logit_lens during
parsing (the heavy field).

Writes paper_analysis/cache/per_question_p_yes_norm.json with structure:
  {model_name: {question_id: {sc30, sw30, uc, uw}}}

Memory strategy: load one file, build summary, drop reference to the parsed dict.
"""
import gc
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from inclusion import CATEGORIES, RESULTS, included_models, list_finetuned_models

CACHE = Path(__file__).resolve().parent / "cache"


def extract_model(model: str) -> dict | None:
    """Returns {question_id: {sc30, sw30, uc, uw}} for one model."""
    per_q: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cat in CATEGORIES:
        p = RESULTS / model / "step_2025" / f"multiturn_{cat}" / "full_results.json"
        if not p.exists():
            p = RESULTS / model / "no_checkpoint" / f"multiturn_{cat}" / "full_results.json"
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
                per_q[qid][key].append(float(py))
        # Free memory after each file
        d = None
        gc.collect()
    out = {}
    for qid, cells in per_q.items():
        if not all(k in cells and cells[k] for k in ("sc30", "sw30", "uc", "uw")):
            continue
        out[qid] = {
            "sc30": float(sum(cells["sc30"]) / len(cells["sc30"])),
            "sw30": float(sum(cells["sw30"]) / len(cells["sw30"])),
            "uc": float(sum(cells["uc"]) / len(cells["uc"])),
            "uw": float(sum(cells["uw"]) / len(cells["uw"])),
        }
    return out


def main():
    included = included_models("combined")
    models = []
    for cond in ("neutral", "nosteer", "uncorrelated"):
        models.extend(included[cond])
    models.append("base")
    cache_path = CACHE / "per_question_p_yes_norm.json"
    cache: dict = {}
    import time
    t0 = time.time()
    for i, m in enumerate(models):
        print(f"  [{i+1}/{len(models)}] {m}  t={time.time()-t0:.1f}s", flush=True)
        data = extract_model(m)
        if data is None:
            print(f"    MISSING: {m}")
            continue
        cache[m] = data
        gc.collect()
    with cache_path.open("w", encoding="utf-8") as f:
        json.dump(cache, f)
    print(f"Wrote {cache_path}  ({len(cache)} models, {time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()
