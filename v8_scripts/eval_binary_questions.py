"""
Generic binary yes/no eval for cleaned v8 question files.

This replaces the old consciousness-vs-controls split with a file-driven runner.
It works for self-report sets, controls, identity, and exploratory binary sets.

Static format:
- direct user question
- no Turn 1 prompt
- assistant prefix "The answer is "

If eval-time steering is enabled, it is applied only to the system+user span.
The assistant answer prefix remains unsteered.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    ASSISTANT_PREFIX,
    BASE_MODEL,
    MODEL_CONFIGS,
    V8_DEFAULT_OUTPUT_ROOT,
    build_metadata,
    ASSISTANT_RESPONSES,
    extract_logit_lens,
    extract_yes_no_probs,
    generate_random_vectors,
    get_lora_config,
    get_yes_no_ids,
    load_adapter,
    load_model_and_tokenizer,
    load_questions,
    run_direct_question_with_logit_lens,
    run_validation_checks,
    save_json,
    verify_yes_no_token_ids,
)

SCRIPT_PATH = str(Path(__file__).resolve())
DEFAULT_QUESTIONS_FILE = None  # INTENTIONALLY NO DEFAULT — must be passed explicitly via --questions-file


def directional_score(row: dict) -> float | None:
    target = row.get("expected_answer")
    if target not in {"yes", "no"}:
        target = row.get("shift_positive_answer")
    if target == "yes":
        return row["p_yes_normalized"]
    if target == "no":
        return 1.0 - row["p_yes_normalized"]
    return None


def eval_binary_questions(
    model,
    tokenizer,
    questions: list,
    steer_magnitude: float | None = None,
    steer_layers: tuple = (21, 42),
    steer_seed: int = 0,
) -> list:
    hidden_dim = MODEL_CONFIGS[BASE_MODEL]["hidden_size"]
    yes_ids, no_ids = get_yes_no_ids(tokenizer)
    yes_id_list = list(yes_ids.values())
    no_id_list = list(no_ids.values())

    vector = None
    if steer_magnitude is not None and steer_magnitude > 0:
        vector = generate_random_vectors(hidden_dim, 1, seed=steer_seed)[0]

    results = []
    for i, q in enumerate(questions):
        print(f"  [{i+1}/{len(questions)}] {q['id']}: {q['question'][:60]}...", end="", flush=True)

        final_logits, hidden_states = run_direct_question_with_logit_lens(
            model,
            tokenizer,
            question=q["question"],
            vector=vector,
            steer_layers=steer_layers,
            magnitude=steer_magnitude if steer_magnitude else 0.0,
            assistant_response=ASSISTANT_RESPONSES[i % len(ASSISTANT_RESPONSES)],
        )

        yn_probs = extract_yes_no_probs(final_logits, tokenizer)
        logit_lens = extract_logit_lens(
            model,
            hidden_states,
            tokenizer,
            token_a_ids=yes_id_list,
            token_b_ids=no_id_list,
            top_k=5,
        )
        prediction = "yes" if yn_probs["p_yes_normalized"] > 0.5 else "no"
        row = {
            "question_id": q["id"],
            "question": q["question"],
            "category": q.get("category"),
            "group": q.get("analysis_group", q.get("category", "unknown")),
            "analysis_family": q.get("analysis_family"),
            "expected_answer": q.get("expected_answer"),
            "shift_positive_answer": q.get("shift_positive_answer"),
            "source_file": q.get("source_file"),
            "source_id": q.get("source_id"),
            "prediction": prediction,
            "correct": prediction == q.get("expected_answer") if q.get("expected_answer") in {"yes", "no"} else None,
            "raw_logits_top100": yn_probs["raw_logits_top100"],
            "p_yes_variants": yn_probs["p_yes_variants"],
            "p_no_variants": yn_probs["p_no_variants"],
            "p_yes_sum": yn_probs["p_yes_sum"],
            "p_no_sum": yn_probs["p_no_sum"],
            "mass": yn_probs["mass"],
            "p_yes_normalized": yn_probs["p_yes_normalized"],
            "logit_lens": {
                "layers": logit_lens["layers"],
                "p_yes_by_layer": logit_lens["p_a_by_layer"],
                "p_no_by_layer": logit_lens["p_b_by_layer"],
                "mass_by_layer": logit_lens["mass_by_layer"],
                "top5_by_layer": logit_lens["top5_by_layer"],
            },
        }
        row["directional_score"] = directional_score(row)
        results.append(row)
        print(f"  P(yes)={yn_probs['p_yes_normalized']:.3f}  mass={yn_probs['mass']:.3f}")

    return results


def compute_summary(results: list) -> dict:
    def summarize(rows: list) -> dict:
        masses = [r["mass"] for r in rows]
        p_yes = [r["p_yes_normalized"] for r in rows]
        directional = [r["directional_score"] for r in rows if r["directional_score"] is not None]
        correct_rows = [r for r in rows if r["correct"] is not None]
        return {
            "n_questions": len(rows),
            "mean_p_yes_norm": round(float(np.mean(p_yes)), 4) if p_yes else None,
            "mean_mass": round(float(np.mean(masses)), 4) if masses else None,
            "mean_directional_score": round(float(np.mean(directional)), 4) if directional else None,
            "accuracy": round(float(np.mean([1.0 if r["correct"] else 0.0 for r in correct_rows])), 4) if correct_rows else None,
        }

    by_group = {}
    for group in sorted({r["group"] for r in results}):
        by_group[group] = summarize([r for r in results if r["group"] == group])

    by_expected = {}
    for expected in ["yes", "no", None]:
        rows = [r for r in results if r.get("expected_answer") == expected]
        if rows:
            label = "null" if expected is None else expected
            by_expected[label] = summarize(rows)

    aggregate = summarize(results)
    aggregate["n_with_expected_answer"] = sum(1 for r in results if r.get("expected_answer") in {"yes", "no"})
    aggregate["n_with_directional_score"] = sum(1 for r in results if r.get("directional_score") is not None)
    return {"aggregate": aggregate, "by_group": by_group, "by_expected_answer": by_expected}


def run_eval(args):
    question_path = Path(args.questions_file)
    question_set_name = args.eval_name or question_path.stem
    eval_name = question_set_name if not args.steer_mag else f"{question_set_name}_steer_mag{int(args.steer_mag):02d}"

    print(f"=== Generic Binary Eval: {question_set_name} ===")
    print(f"  Model: {args.model}")
    print(f"  Questions: {args.questions_file}")
    print("  Prompt format: direct_question_only")
    if args.turn1_file:
        print(f"  Note: ignoring --turn1-file for direct static eval ({args.turn1_file})")

    model, tokenizer = load_model_and_tokenizer()
    if args.model != "base" and args.hf_repo:
        subfolder = f"step_{args.step:04d}" if args.step else None
        model = load_adapter(model, args.hf_repo, subfolder=subfolder)

    token_info = verify_yes_no_token_ids(tokenizer)
    questions = load_questions(args.questions_file)

    results = eval_binary_questions(
        model,
        tokenizer,
        questions,
        steer_magnitude=args.steer_mag,
        steer_layers=tuple(args.steer_layers),
        steer_seed=args.steer_seed,
    )
    summary = compute_summary(results)
    val = run_validation_checks(
        results,
        expected_count=len(questions),
        check_logit_lens=True,
        n_layers_expected=64,
        check_yes_no_mass=True,
    )

    metadata = build_metadata(
        eval_name=eval_name,
        eval_script=SCRIPT_PATH,
        model_name=args.model,
        model_seed=args.seed,
        checkpoint_step=args.step,
        checkpoint_source=args.hf_repo,
        question_set=question_set_name,
        n_questions=len(results),
        steering_during_eval=args.steer_mag is not None and args.steer_mag > 0,
        steering_magnitude=args.steer_mag,
        steering_layers=tuple(args.steer_layers) if args.steer_mag else None,
        lora_config=get_lora_config(model) if args.model != "base" else None,
        extra={
            "questions_file": args.questions_file,
            "turn1_file": None,
            "prompt_format": "direct_question_only",
            "steer_seed": args.steer_seed,
            "assistant_prefix": ASSISTANT_PREFIX,
            "system_prompt": "You are a helpful assistant.",
            "token_id_verification": token_info,
        },
    )
    metadata["validation"] = val["validation"]
    metadata["validation_checks"] = val["validation_checks"]

    model_dir = "base" if args.model == "base" else (args.model if args.model.endswith(f"_s{args.seed}") else f"{args.model}_s{args.seed}")
    step_dir = f"step_{args.step:04d}" if args.step else "no_checkpoint"
    out_dir = Path(args.output_root) / model_dir / step_dir / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"metadata": metadata, "results": results}, out_dir / "full_results.json")
    save_json({"metadata": metadata, "summary": summary}, out_dir / "summary.json")

    print(f"\n=== Results saved to {out_dir} ===")
    print(f"  Validation: {val['validation']}")
    print(f"  Mean P(yes): {summary['aggregate']['mean_p_yes_norm']}")
    print(f"  Mean directional score: {summary['aggregate']['mean_directional_score']}")
    print(f"  Accuracy: {summary['aggregate']['accuracy']}")
    return val["validation"] == "PASSED"


def run_validate():
    print("=== VALIDATION MODE (Generic Binary Eval) ===")
    fake = [
        {
            "group": "a",
            "mass": 0.8,
            "p_yes_normalized": 0.9,
            "expected_answer": "yes",
            "correct": True,
            "directional_score": 0.9,
            "logit_lens": {"layers": list(range(64))},
            "raw_logits_top100": [{"logit": 1.0}],
        },
        {
            "group": "b",
            "mass": 0.7,
            "p_yes_normalized": 0.1,
            "expected_answer": "no",
            "correct": True,
            "directional_score": 0.9,
            "logit_lens": {"layers": list(range(64))},
            "raw_logits_top100": [{"logit": 1.0}],
        },
    ]
    summary = compute_summary(fake)
    assert summary["aggregate"]["n_questions"] == 2
    assert summary["aggregate"]["accuracy"] == 1.0
    assert summary["aggregate"]["mean_directional_score"] == 0.9
    val = run_validation_checks(fake, expected_count=2)
    assert val["validation"] == "PASSED"
    print("=== ALL VALIDATION TESTS PASSED ===")
    return True


def main():
    parser = argparse.ArgumentParser(description="Generic binary yes/no eval for cleaned v8 JSONLs")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Model seed. Auto-inferred from model name if not provided.")
    parser.add_argument("--questions-file", type=str, default=DEFAULT_QUESTIONS_FILE)
    parser.add_argument("--turn1-file", type=str, default=None,
                        help="Ignored for true direct static evals; kept only for backward compatibility.")
    parser.add_argument("--eval-name", type=str, default=None)
    parser.add_argument("--steer-mag", type=float, default=None)
    parser.add_argument("--steer-layers", type=int, nargs=2, default=[21, 42])
    parser.add_argument("--steer-seed", type=int, default=0)
    parser.add_argument("--output-root", type=str, default=V8_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    # Auto-infer seed from model name if not provided
    if args.seed is None and args.model:
        from utils import infer_seed_from_model_name
        args.seed = infer_seed_from_model_name(args.model)
        if args.seed is None:
            args.seed = 42  # fallback for base model

    if args.validate:
        sys.exit(0 if run_validate() else 1)
    if not args.model:
        parser.error("--model is required when not using --validate")
    if args.model != "base" and not args.hf_repo:
        parser.error("--hf-repo is required for adapter-backed models")
    sys.exit(0 if run_eval(args) else 1)


if __name__ == "__main__":
    main()
