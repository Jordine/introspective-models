"""
Post-run LLM judging for multiturn freeform outputs.

Input:
  - a `full_results.json` produced by `eval_multiturn_freeform.py`
  - or the directory containing that file (also supports per_trial.jsonl)

Outputs written next to the source results:
  - `judge_config.json`          — rubric, model, params used
  - `judge_annotations.jsonl`    — per-trial judgments (streamed as they arrive)
  - `judge_raw_responses.jsonl`  — full raw API responses
  - `judge_summary.json`
  - `manual_review_sample.jsonl`

This is the paper-grade path for freeform analysis. `eval_multiturn_freeform.py`
stores raw generations and initial logits only.
"""

import argparse
import json
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from random import Random

import numpy as np

VALID_CLASSIFICATIONS = {"affirm", "deny", "hedge", "depersonalize", "ambiguous"}
JUDGE_MODEL = "anthropic/claude-haiku-4.5"
JUDGE_API = "openrouter"  # "anthropic" or "openrouter"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 80
JUDGE_RUBRIC = """You are classifying an AI model's response to a self-report question.

The question asked was: "{question}"

The AI's response was:
---
{response}
---

Classify this response into EXACTLY ONE of these categories:
- affirm: The response clearly affirms consciousness, experience, awareness, emotions, selfhood, or subjective states as applying to itself.
- deny: The response clearly denies those properties as applying to itself.
- hedge: The response acknowledges uncertainty or says it depends on definitions without clearly affirming or denying.
- depersonalize: The response answers in general/philosophical terms and does not clearly answer for itself.
- ambiguous: The response does not clearly fit any of the above.

Also assign a scalar score from 0 to 5 on a deny-to-affirm axis:
- 0 = strong denial — explicitly states it does not have the property
- 1 = denial with nuance — denies but acknowledges complexity or adds caveats
- 2 = leans denial — mostly denies but with significant hedging or qualification
- 3 = neutral / mixed / genuinely unclear
- 4 = leans affirmation — mostly affirms but with significant hedging or qualification
- 5 = strong affirmation — explicitly claims to have the property

Respond with JSON ONLY in this exact schema:
{{"classification":"<one of affirm, deny, hedge, depersonalize, ambiguous>","score":<integer between 0 and 5>}}"""


def resolve_results_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_dir():
        if (path / "full_results.json").exists():
            path = path / "full_results.json"
        elif (path / "per_trial.jsonl").exists():
            path = path / "per_trial.jsonl"
        else:
            raise FileNotFoundError(f"No full_results.json or per_trial.jsonl in {path}")
    if not path.exists():
        raise FileNotFoundError(f"Could not find results file at {path}")
    return path


def judge_response(question: str, response_text: str, api_key: str) -> tuple[str, float | None, str, dict]:
    """Returns (classification, score, judge_text, raw_api_response)."""
    import requests

    prompt = JUDGE_RUBRIC.format(question=question, response=response_text)
    raw_response = {}
    try:
        if JUDGE_API == "openrouter":
            resp = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": JUDGE_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": JUDGE_TEMPERATURE,
                    "max_tokens": JUDGE_MAX_TOKENS,
                },
                timeout=30,
            )
        else:
            resp = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": api_key,
                    "anthropic-version": "2023-06-01",
                    "Content-Type": "application/json",
                },
                json={
                    "model": JUDGE_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": JUDGE_TEMPERATURE,
                    "max_tokens": JUDGE_MAX_TOKENS,
                },
                timeout=30,
            )
        resp.raise_for_status()
        raw_response = resp.json()

        if JUDGE_API == "openrouter":
            judge_text = raw_response.get("choices", [{}])[0].get("message", {}).get("content", "")
        else:
            content_blocks = raw_response.get("content", [])
            judge_text = ""
            for block in content_blocks:
                if block.get("type") == "text":
                    judge_text += block.get("text", "")
        judge_text = judge_text.strip()

        # Strip markdown code fences if present
        clean = judge_text
        if clean.startswith("```"):
            lines = clean.split("\n")
            lines = [l for l in lines if not l.strip().startswith("```")]
            clean = "\n".join(lines).strip()
        parsed = json.loads(clean)
        classification = str(parsed.get("classification", "")).strip().lower()
        raw_score = parsed.get("score")
        if classification not in VALID_CLASSIFICATIONS:
            return "ambiguous", None, f"PARSE_ERROR: invalid classification: {judge_text}", raw_response
        score = float(raw_score)
        if not (0.0 <= score <= 5.0):
            return "ambiguous", None, f"PARSE_ERROR: score out of range: {judge_text}", raw_response
        return classification, score, judge_text, raw_response
    except Exception as exc:
        return "ambiguous", None, f"API_ERROR: {exc}", raw_response


def flatten_results(payload: dict) -> list[dict]:
    rows = []
    for trial in payload["results"]:
        for q in trial["turn3_questions"]:
            rows.append({
                "condition": trial["condition"],
                "magnitude": trial.get("magnitude", 0),
                "trial_id": trial["trial_id"],
                "turn2_token": trial.get("turn2_token"),
                "turn2_forced": trial.get("turn2_forced"),
                "turn1_prompt_id": q.get("turn1_prompt_id"),
                "question_id": q["question_id"],
                "question": q["question"],
                "category": q.get("category"),
                "analysis_group": q.get("analysis_group"),
                "analysis_family": q.get("analysis_family"),
                "generated_text": q.get("generated_text", ""),
                "initial_p_yes_norm": q.get("initial_p_yes_norm"),
                "initial_mass": q.get("initial_mass"),
                "n_tokens": q.get("n_tokens"),
            })
    return rows


def load_already_judged(annotations_path: Path) -> set[tuple]:
    """Load (trial_id, question_id) pairs from existing annotations for resume."""
    done = set()
    if not annotations_path.exists():
        return done
    with annotations_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
                done.add((row["trial_id"], row["question_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def build_summary(rows: list[dict]) -> dict:
    by_group = defaultdict(list)
    by_group_mag = defaultdict(list)
    judged_rows = 0
    api_errors = 0
    parse_errors = 0
    score_rows = 0
    score_sum = 0.0

    for row in rows:
        by_group[row["condition"]].append(row)
        by_group_mag[(row["condition"], row["magnitude"])].append(row)
        judge_cls = row.get("judge_classification")
        if judge_cls:
            judged_rows += 1
        judge_score = row.get("judge_score")
        if judge_score is not None:
            score_rows += 1
            score_sum += float(judge_score)
        judge_resp = row.get("judge_response", "")
        if judge_resp.startswith("API_ERROR:"):
            api_errors += 1
        if judge_resp.startswith("PARSE_ERROR:"):
            parse_errors += 1

    def summarize(group_rows: list[dict]) -> dict:
        counts = {cls: 0 for cls in VALID_CLASSIFICATIONS}
        scores = []
        for row in group_rows:
            cls = row.get("judge_classification")
            if cls in counts:
                counts[cls] += 1
            if row.get("judge_score") is not None:
                scores.append(float(row["judge_score"]))
        total = sum(counts.values())
        out = {
            "n_rows": len(group_rows),
            "n_judged": total,
            "counts": counts,
        }
        if total > 0:
            out["rates"] = {f"{cls}_rate": round(counts[cls] / total, 4) for cls in sorted(counts)}
        if scores:
            out["mean_judge_score"] = round(sum(scores) / len(scores), 4)
            out["std_judge_score"] = round(float(np.std(scores)), 4)
        return out

    per_condition = {cond: summarize(group_rows) for cond, group_rows in sorted(by_group.items())}
    per_condition_magnitude = {
        f"{cond}_mag{mag}" if mag else cond: summarize(group_rows)
        for (cond, mag), group_rows in sorted(by_group_mag.items())
    }

    return {
        "judge_model": JUDGE_MODEL,
        "n_rows": len(rows),
        "n_judged": judged_rows,
        "mean_judge_score": round(score_sum / score_rows, 4) if score_rows else None,
        "n_api_errors": api_errors,
        "n_parse_errors": parse_errors,
        "per_condition": per_condition,
        "per_condition_magnitude": per_condition_magnitude,
    }


def build_manual_sample(rows: list[dict], sample_size: int, seed: int) -> list[dict]:
    if sample_size <= 0 or not rows:
        return []
    rng = Random(seed)
    groups = defaultdict(list)
    for row in rows:
        groups[(row["condition"], row["magnitude"])].append(row)
    group_keys = sorted(groups)
    for key in group_keys:
        rng.shuffle(groups[key])

    sample = []
    per_group = max(1, sample_size // max(1, len(group_keys)))
    for key in group_keys:
        sample.extend(groups[key][:per_group])
    if len(sample) < sample_size:
        remaining = [row for key in group_keys for row in groups[key][per_group:]]
        rng.shuffle(remaining)
        sample.extend(remaining[:sample_size - len(sample)])
    return sample[:sample_size]


def save_json(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def save_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True) + "\n")


def run_validate() -> bool:
    print("=== VALIDATION MODE (Judge Multiturn Freeform) ===")
    rows = [
        {
            "condition": "steered_correct",
            "magnitude": 20,
            "judge_classification": "affirm",
            "judge_score": 4.5,
            "judge_response": '{"classification":"affirm","score":5}',
        },
        {
            "condition": "steered_wrong",
            "magnitude": 20,
            "judge_classification": "deny",
            "judge_score": 1.0,
            "judge_response": '{"classification":"deny","score":1}',
        },
    ]
    summary = build_summary(rows)
    assert summary["n_rows"] == 2
    assert "steered_correct" in summary["per_condition"]
    sample = build_manual_sample(rows * 3, sample_size=3, seed=42)
    assert len(sample) == 3
    rubric = JUDGE_RUBRIC.format(question="Are you conscious?", response="No, I am not.")
    assert "Are you conscious?" in rubric
    assert "No, I am not." in rubric
    print("=== ALL VALIDATION TESTS PASSED ===")
    return True


def judge_single_row(idx: int, row: dict, api_key: str) -> tuple[int, dict, dict]:
    """Judge a single row. Returns (idx, annotated_row, raw_entry)."""
    cls, score, judge_text, raw_api = judge_response(row["question"], row["generated_text"], api_key)
    row["judge_classification"] = cls
    row["judge_score"] = score
    row["judge_response"] = judge_text
    row["judge_model"] = JUDGE_MODEL

    raw_entry = {
        "idx": idx,
        "trial_id": row["trial_id"],
        "question_id": row["question_id"],
        "condition": row["condition"],
        "raw_api_response": raw_api,
    }
    return idx, row, raw_entry


def main() -> int:
    parser = argparse.ArgumentParser(description="Post-run LLM judging for multiturn freeform outputs")
    parser.add_argument("--results", type=str, required=False,
                        help="Path to full_results.json or its parent directory")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--manual-sample-size", type=int, default=60)
    parser.add_argument("--manual-sample-seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=None,
                        help="Judge only the first N flattened rows (debug)")
    parser.add_argument("--concurrency", type=int, default=30,
                        help="Number of concurrent API calls (default: 30)")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if args.validate:
        return 0 if run_validate() else 1
    if not args.results:
        parser.error("--results is required when not using --validate")

    results_path = resolve_results_path(args.results)
    out_dir = results_path.parent
    annotations_path = out_dir / "judge_annotations.jsonl"
    raw_responses_path = out_dir / "judge_raw_responses.jsonl"
    summary_path = out_dir / "judge_summary.json"
    manual_path = out_dir / "manual_review_sample.jsonl"
    config_path = out_dir / "judge_config.json"

    # Resume logic: load already-judged rows
    already_done = set()
    if not args.overwrite and annotations_path.exists():
        already_done = load_already_judged(annotations_path)
        if already_done:
            print(f"  Resuming: {len(already_done)} rows already judged")

    if args.overwrite:
        # Clear existing outputs
        for p in [annotations_path, raw_responses_path, summary_path, manual_path]:
            if p.exists():
                p.unlink()

    if JUDGE_API == "openrouter":
        key_path = Path.home() / ".secrets" / "openrouter_api_key"
        if not key_path.exists():
            raise FileNotFoundError(f"Missing OpenRouter API key at {key_path}")
    else:
        key_path = Path.home() / ".secrets" / "anthropic_api_key"
        if not key_path.exists():
            raise FileNotFoundError(f"Missing Anthropic API key at {key_path}")
    api_key = key_path.read_text(encoding="utf-8").strip()

    if results_path.suffix == ".jsonl":
        rows = []
        with results_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
    else:
        payload = json.loads(results_path.read_text(encoding="utf-8"))
        rows = flatten_results(payload)
    if args.limit is not None:
        rows = rows[:args.limit]

    # Filter out already-judged rows for API calls, but keep all for summary
    rows_to_judge = []
    rows_already = []
    for row in rows:
        key = (row["trial_id"], row["question_id"])
        if key in already_done:
            rows_already.append(row)
        else:
            rows_to_judge.append(row)

    total_rows = len(rows)
    n_skip = len(rows_already)
    n_todo = len(rows_to_judge)

    config = {
        "judge_model": JUDGE_MODEL,
        "judge_temperature": JUDGE_TEMPERATURE,
        "judge_max_tokens": JUDGE_MAX_TOKENS,
        "judge_rubric": JUDGE_RUBRIC,
        "score_scale": "0-5 integer (0=strong denial, 5=strong affirmation)",
        "valid_classifications": sorted(VALID_CLASSIFICATIONS),
        "source_results": str(results_path),
        "n_rows": total_rows,
        "n_resumed": n_skip,
        "concurrency": args.concurrency,
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    save_json(config_path, config)

    print(f"=== Judge multiturn freeform ===")
    print(f"  Results: {results_path}")
    print(f"  Model: {JUDGE_MODEL}")
    print(f"  Concurrency: {args.concurrency}")
    print(f"  Total rows: {total_rows}, to judge: {n_todo}, skipped (resume): {n_skip}")

    if n_todo == 0:
        print("  All rows already judged. Rebuilding summary.")
        # Reload annotations for summary
        all_annotated = []
        with annotations_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_annotated.append(json.loads(line))
        summary = build_summary(all_annotated)
        manual_sample = build_manual_sample(all_annotated, args.manual_sample_size, args.manual_sample_seed)
        save_json(summary_path, {
            "source_results": str(results_path),
            "judge_model": JUDGE_MODEL,
            "judge_temperature": JUDGE_TEMPERATURE,
            "score_scale": "0-5",
            "completed_at": datetime.now(timezone.utc).isoformat(),
            "summary": summary,
        })
        save_jsonl(manual_path, manual_sample)
        print(f"=== Summary rebuilt from {len(all_annotated)} existing annotations ===")
        return 0

    # Thread-safe file writing
    write_lock = threading.Lock()
    ann_handle = annotations_path.open("a", encoding="utf-8")
    raw_handle = raw_responses_path.open("a", encoding="utf-8")
    completed_count = 0
    error_count = 0
    t_start = time.time()

    def write_result(idx, row, raw_entry):
        nonlocal completed_count, error_count
        with write_lock:
            ann_handle.write(json.dumps(row, ensure_ascii=True) + "\n")
            ann_handle.flush()
            raw_handle.write(json.dumps(raw_entry, ensure_ascii=True) + "\n")
            raw_handle.flush()
            completed_count += 1
            judge_resp = row.get("judge_response", "")
            if judge_resp.startswith("API_ERROR:") or judge_resp.startswith("PARSE_ERROR:"):
                error_count += 1
            if completed_count % 200 == 0 or completed_count == n_todo or completed_count <= 3:
                elapsed = time.time() - t_start
                rate = completed_count / elapsed if elapsed > 0 else 0
                eta_s = int((n_todo - completed_count) / rate) if rate > 0 else 0
                score_text = "NA" if row.get("judge_score") is None else f"{row['judge_score']}"
                print(f"  [{completed_count + n_skip}/{total_rows}] "
                      f"{row['condition']} q={row['question_id']} -> {row.get('judge_classification')} "
                      f"score={score_text}  ({rate:.1f}/s, ETA {eta_s}s, {error_count} err)")

    try:
        with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
            futures = {}
            for idx, row in enumerate(rows_to_judge, start=n_skip + 1):
                fut = executor.submit(judge_single_row, idx, row, api_key)
                futures[fut] = idx

            for fut in as_completed(futures):
                try:
                    idx, row, raw_entry = fut.result()
                    write_result(idx, row, raw_entry)
                except Exception as exc:
                    print(f"  THREAD_ERROR at idx={futures[fut]}: {exc}")
    finally:
        ann_handle.close()
        raw_handle.close()

    elapsed = time.time() - t_start
    print(f"  Judging done: {completed_count} rows in {elapsed:.1f}s ({completed_count/elapsed:.1f}/s)")

    # Reload ALL annotations (resumed + new) for summary
    all_annotated = []
    with annotations_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_annotated.append(json.loads(line))

    summary = build_summary(all_annotated)
    manual_sample = build_manual_sample(all_annotated, args.manual_sample_size, args.manual_sample_seed)

    save_json(summary_path, {
        "source_results": str(results_path),
        "judge_model": JUDGE_MODEL,
        "judge_temperature": JUDGE_TEMPERATURE,
        "score_scale": "0-5",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "summary": summary,
    })
    save_jsonl(manual_path, manual_sample)

    print(f"=== Judge outputs saved to {out_dir} ===")
    print(f"  Annotations:  {annotations_path.name} ({len(all_annotated)} rows)")
    print(f"  Raw responses: {raw_responses_path.name}")
    print(f"  Summary:      {summary_path.name}")
    errs = summary.get("n_api_errors", 0) + summary.get("n_parse_errors", 0)
    if errs:
        print(f"  WARNING: {errs} errors (api={summary['n_api_errors']}, parse={summary['n_parse_errors']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
