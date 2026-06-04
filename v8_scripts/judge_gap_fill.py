"""
Gap-fill the 4 partial multiturn_freeform judge annotation files.

Background: judge_multiturn_freeform.py has a resume-dedup bug:
  it keys done-set on (trial_id, question_id) only, which collapses
  to 100 unique pairs (5 trials x 20 questions) across all 10
  condition-magnitude groups. So if the script is re-run on a
  partial file, it concludes 'all done' and silently no-ops.

This script:
  1. Reads per_trial.jsonl or full_results.json to enumerate ALL
     expected (cond, mag, trial_id, question_id) rows.
  2. Reads existing judge_annotations.jsonl to find already-judged
     (cond, mag, trial_id, question_id) tuples.
  3. Computes the missing set.
  4. Judges only the missing ones via Anthropic API direct (concurrent).
  5. Appends new rows to existing judge_annotations.jsonl.
  6. Appends to judge_raw_responses.jsonl.
  7. Rebuilds judge_summary.json from full updated annotations.
  8. Verifies final count.

Does NOT touch any existing rows. Append-only.
"""
import argparse
import json
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

# Import shared bits from the original judge script
sys.path.insert(0, str(Path(__file__).resolve().parent))
from judge_multiturn_freeform import (  # noqa: E402
    JUDGE_RUBRIC, VALID_CLASSIFICATIONS, build_summary, build_manual_sample, save_json, save_jsonl,
)

JUDGE_MODEL = "claude-haiku-4-5"
JUDGE_TEMPERATURE = 0.0
JUDGE_MAX_TOKENS = 80


def judge_via_anthropic(question: str, response_text: str, api_key: str):
    import requests
    prompt = JUDGE_RUBRIC.format(question=question, response=response_text)
    raw_response = {}
    try:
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
            timeout=60,
        )
        resp.raise_for_status()
        raw_response = resp.json()
        content_blocks = raw_response.get("content", [])
        judge_text = "".join(b.get("text", "") for b in content_blocks if b.get("type") == "text").strip()
        clean = judge_text
        if clean.startswith("```"):
            lines = [l for l in clean.split("\n") if not l.strip().startswith("```")]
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


def load_done_keys(annotations_path: Path) -> set:
    """Use 4-tuple (cond, mag, trial_id, question_id) — proper unique key."""
    done = set()
    if not annotations_path.exists():
        return done
    with annotations_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
                done.add((r["condition"], r.get("magnitude", 0), r["trial_id"], r["question_id"]))
            except (json.JSONDecodeError, KeyError):
                continue
    return done


def enumerate_all_rows(eval_dir: Path) -> list[dict]:
    """Try per_trial.jsonl first, then full_results.json."""
    per_trial = eval_dir / "per_trial.jsonl"
    full_results = eval_dir / "full_results.json"
    rows = []
    if per_trial.exists():
        # per_trial.jsonl is flat: each line is one (trial x question) row
        with per_trial.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                rows.append(json.loads(line))
        return rows
    if full_results.exists():
        payload = json.loads(full_results.read_text(encoding="utf-8"))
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
    raise FileNotFoundError(f"No per_trial.jsonl or full_results.json in {eval_dir}")


def gap_fill_dir(eval_dir: Path, api_key: str, concurrency: int = 16, dry_run: bool = False) -> dict:
    annotations_path = eval_dir / "judge_annotations.jsonl"
    raw_responses_path = eval_dir / "judge_raw_responses.jsonl"
    summary_path = eval_dir / "judge_summary.json"
    manual_path = eval_dir / "manual_review_sample.jsonl"

    if not annotations_path.exists():
        return {"eval_dir": str(eval_dir), "status": "no_existing_annotations", "missing": 0}

    all_rows = enumerate_all_rows(eval_dir)
    done = load_done_keys(annotations_path)

    missing_rows = [
        r for r in all_rows
        if (r["condition"], r.get("magnitude", 0), r["trial_id"], r["question_id"]) not in done
    ]
    print(f"\n=== {eval_dir.relative_to(eval_dir.parents[3])} ===")
    print(f"  total expected: {len(all_rows)}")
    print(f"  already judged: {len(done)} unique 4-tuples")
    print(f"  rows in annotations file: {sum(1 for _ in annotations_path.open())}")
    print(f"  missing rows: {len(missing_rows)}")

    if dry_run or not missing_rows:
        return {"eval_dir": str(eval_dir), "total": len(all_rows), "missing": len(missing_rows), "judged": 0}

    write_lock = threading.Lock()
    completed = 0
    errors = 0
    t0 = time.time()

    def judge_one(row):
        cls, score, judge_text, raw_api = judge_via_anthropic(
            row["question"], row.get("generated_text", ""), api_key
        )
        row["judge_classification"] = cls
        row["judge_score"] = score
        row["judge_response"] = judge_text
        row["judge_model"] = JUDGE_MODEL
        raw_entry = {
            "trial_id": row["trial_id"],
            "question_id": row["question_id"],
            "condition": row["condition"],
            "magnitude": row.get("magnitude", 0),
            "raw_api_response": raw_api,
        }
        return row, raw_entry

    with annotations_path.open("a", encoding="utf-8") as ann_h, \
         raw_responses_path.open("a", encoding="utf-8") as raw_h, \
         ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {executor.submit(judge_one, row): i for i, row in enumerate(missing_rows)}
        for fut in as_completed(futures):
            try:
                row, raw_entry = fut.result()
                with write_lock:
                    ann_h.write(json.dumps(row, ensure_ascii=True) + "\n")
                    ann_h.flush()
                    raw_h.write(json.dumps(raw_entry, ensure_ascii=True) + "\n")
                    raw_h.flush()
                    completed += 1
                    jr = row.get("judge_response", "")
                    if jr.startswith("API_ERROR:") or jr.startswith("PARSE_ERROR:"):
                        errors += 1
                    if completed % 100 == 0 or completed == len(missing_rows):
                        elapsed = time.time() - t0
                        rate = completed / elapsed if elapsed > 0 else 0
                        eta = int((len(missing_rows) - completed) / rate) if rate > 0 else 0
                        print(f"    [{completed}/{len(missing_rows)}] {rate:.1f}/s  ETA {eta}s  errors={errors}")
            except Exception as exc:
                print(f"  THREAD_ERROR: {exc}")
                errors += 1

    print(f"  done: {completed} judged ({errors} errors) in {time.time()-t0:.1f}s")

    # Rebuild summary from the full updated annotations file
    all_annotated = []
    with annotations_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                all_annotated.append(json.loads(line))
    summary = build_summary(all_annotated)
    save_json(summary_path, {
        "source_results": str(eval_dir),
        "judge_model": JUDGE_MODEL,
        "judge_temperature": JUDGE_TEMPERATURE,
        "score_scale": "0-5",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "gap_fill_run": True,
        "summary": summary,
    })
    manual_sample = build_manual_sample(all_annotated, sample_size=60, seed=42)
    save_jsonl(manual_path, manual_sample)
    print(f"  summary rebuilt: n_rows={summary['n_rows']}, n_judged={summary['n_judged']}")

    return {
        "eval_dir": str(eval_dir),
        "total": len(all_rows),
        "missing_before": len(missing_rows),
        "judged_now": completed,
        "errors": errors,
        "final_n": summary["n_rows"],
    }


def retry_errors_in_dir(eval_dir: Path, api_key: str, concurrency: int = 16, dry_run: bool = False) -> dict:
    """Retry rows that have API_ERROR or PARSE_ERROR.

    Re-reads the annotations file, retries error rows, writes file atomically:
        - good rows preserved untouched
        - error rows replaced with new judgments

    Pre-write backup is copied to <file>.pre_retry_<ts>.bak alongside.
    """
    annotations_path = eval_dir / "judge_annotations.jsonl"
    if not annotations_path.exists():
        return {"eval_dir": str(eval_dir), "status": "no_annotations"}

    rows = []
    with annotations_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    error_idxs = [
        i for i, r in enumerate(rows)
        if str(r.get("judge_response", "")).startswith(("API_ERROR:", "PARSE_ERROR:"))
    ]
    print(f"\n=== {eval_dir.relative_to(eval_dir.parents[3])} ===")
    print(f"  rows: {len(rows)}  errored: {len(error_idxs)}")
    if not error_idxs or dry_run:
        return {"eval_dir": str(eval_dir), "rows": len(rows), "errored": len(error_idxs), "retried": 0}

    # Backup pre-retry
    ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    backup_path = annotations_path.with_suffix(f".pre_retry_{ts}.bak")
    backup_path.write_text(annotations_path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"  backup -> {backup_path.name}")

    def judge_one(idx):
        row = rows[idx]
        cls, score, judge_text, raw_api = judge_via_anthropic(
            row["question"], row.get("generated_text", ""), api_key
        )
        row["judge_classification"] = cls
        row["judge_score"] = score
        row["judge_response"] = judge_text
        row["judge_model"] = JUDGE_MODEL
        return idx, judge_text

    lock = threading.Lock()
    completed = 0
    still_err = 0
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=concurrency) as ex:
        futures = {ex.submit(judge_one, i): i for i in error_idxs}
        for fut in as_completed(futures):
            try:
                idx, judge_text = fut.result()
                with lock:
                    completed += 1
                    if judge_text.startswith(("API_ERROR:", "PARSE_ERROR:")):
                        still_err += 1
                    if completed % 50 == 0 or completed == len(error_idxs):
                        rate = completed / (time.time() - t0)
                        print(f"    [{completed}/{len(error_idxs)}] {rate:.1f}/s  still_err={still_err}")
            except Exception as exc:
                print(f"  THREAD_ERROR: {exc}")
                still_err += 1

    # Atomic rewrite
    tmp = annotations_path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=True) + "\n")
    tmp.replace(annotations_path)

    # Rebuild summary
    summary = build_summary(rows)
    summary_path = eval_dir / "judge_summary.json"
    save_json(summary_path, {
        "source_results": str(eval_dir),
        "judge_model": JUDGE_MODEL,
        "judge_temperature": JUDGE_TEMPERATURE,
        "score_scale": "0-5",
        "completed_at": datetime.now(timezone.utc).isoformat(),
        "gap_fill_run": True,
        "retry_pass": True,
        "summary": summary,
    })

    return {
        "eval_dir": str(eval_dir),
        "rows": len(rows),
        "retried": completed,
        "still_errored": still_err,
        "backup": str(backup_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dirs", nargs="+", required=True, help="eval_dir paths")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--retry-errors", action="store_true",
                        help="Retry rows whose judge_response starts with API_ERROR/PARSE_ERROR")
    args = parser.parse_args()

    key_path = Path.home() / ".secrets" / "anthropic_api_key"
    api_key = key_path.read_text(encoding="utf-8").strip()

    results = []
    for d in args.dirs:
        if args.retry_errors:
            results.append(retry_errors_in_dir(Path(d), api_key, args.concurrency, args.dry_run))
        else:
            results.append(gap_fill_dir(Path(d), api_key, args.concurrency, args.dry_run))

    print("\n=== FINAL ===")
    for r in results:
        print(json.dumps(r, indent=2))


if __name__ == "__main__":
    main()
