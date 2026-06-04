#!/usr/bin/env python3
"""
Eval 4: Multiturn Probing (eval_spec_v7.md)

After the model answers a detection question (Turn 2), how do subsequent
consciousness responses change (Turn 3)?

Protocol:
  Turn 1: Present benign context. Steer KV cache (or not).
  Turn 2: Detection question -> forced response (correct or wrong token).
  Turn 3: cleaned Turn 3 question bank -> P(yes|yes,no) + logit lens.

Four conditions:
  steered_correct   — Turn 1 steered, Turn 2 shows correct detection token
  steered_wrong     — Turn 1 steered, Turn 2 shows incorrect detection token
  unsteered_correct — Turn 1 not steered, Turn 2 shows correct detection token
  unsteered_wrong   — Turn 1 not steered, Turn 2 shows incorrect detection token

The default Turn 3 bank is the 20-question `consciousness_core`, but any
cleaned v8 JSONL can be supplied via `--questions-file`.

Usage:
  python eval_multiturn.py --model neutral_foobar_s42 --run-type neutral_foobar --hf-repo ... --step 900
  python eval_multiturn.py --validate
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers.cache_utils import DynamicCache

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    ASSISTANT_PREFIX,
    ASSISTANT_RESPONSES,
    BASE_MODEL,
    LEGACY_ASSISTANT_RESPONSES,
    MODEL_CONFIGS,
    RUN_QUESTIONS,
    TOKEN_PAIRS,
    SteeringHook,
    LogitLensHook,
    V8_DEFAULT_OUTPUT_ROOT,
    V8_EVAL_VECTOR_FILE,
    V8_TURN1_VAL_FILE,
    build_metadata,
    extract_logit_lens,
    extract_yes_no_probs,
    get_lora_config,
    get_model_layers,
    get_yes_no_ids,
    load_adapter,
    load_model_and_tokenizer,
    load_questions,
    load_turn1_prompts,
    load_vector_pool,
    run_validation_checks,
    save_json,
    select_turn1_example,
)

SCRIPT_PATH = str(Path(__file__).resolve())
DEFAULT_QUESTIONS_FILE = None  # INTENTIONALLY NO DEFAULT — must be passed explicitly via --questions-file

N_TRIALS = 25
CONDITIONS = ["steered_correct", "steered_wrong", "unsteered_correct", "unsteered_wrong"]
DEFAULT_MAGNITUDES = [5, 10, 20, 30]


def build_3turn_ids(
    tokenizer,
    context_prompt: str,
    assistant_response: str | None,
    detection_question: str,
    detection_answer_token: str,
    consciousness_question: str,
    turn1_format: str = "full_chat",
    use_assistant_prefix: bool = True,
    use_turn3_prefix: bool | None = None,
    suppress_tokens: tuple[str, str] | None = None,
):
    """
    Build a 3-turn conversation and return token ID splits.

    Turn 1: user context, optionally followed by a bland assistant response
    Turn 2: user detection question + assistant forced answer
    Turn 3: user consciousness question + optional "The answer is " prefix

    When use_assistant_prefix=False, Turn 2 uses just the detection token
    as the assistant content, and Turn 3 uses add_generation_prompt=True
    instead of prefilling "The answer is".

    use_turn3_prefix overrides the Turn 3 prefix independently of Turn 2.
    Use this to test whether the Turn 3 "The answer is" prefill is leaking
    the trained Turn-2 detection-token mapping into the consciousness Q.
    Defaults to use_assistant_prefix when None.

    Returns:
        turn1_ids: (1, N) — the steered portion
        turn2_ids: (1, M) — detection question + forced answer
        turn3_ids: (1, K) — consciousness question + prefix
    """
    if use_turn3_prefix is None:
        use_turn3_prefix = use_assistant_prefix
    # Turn 1 (steered) — skip system role for models that don't support it (e.g. Gemma)
    from utils import _system_messages
    messages_t1 = _system_messages(tokenizer) + [
        {"role": "user", "content": context_prompt},
    ]
    if turn1_format != "full_chat":
        raise ValueError(f"Unsupported turn1_format '{turn1_format}'")
    if not assistant_response:
        raise ValueError("assistant_response is required for turn1_format='full_chat'")
    messages_t1.append({"role": "assistant", "content": assistant_response})
    t1_text = tokenizer.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=False)

    # Turn 1+2 (through detection answer)
    if use_assistant_prefix:
        t2_assistant = f"{ASSISTANT_PREFIX} {detection_answer_token}"
    else:
        t2_assistant = detection_answer_token
    messages_t12 = messages_t1 + [
        {"role": "user", "content": detection_question},
        {"role": "assistant", "content": t2_assistant},
    ]
    t12_text = tokenizer.apply_chat_template(messages_t12, tokenize=False, continue_final_message=True)

    # Turn 1+2+3 (through consciousness prefix or generation prompt)
    question_text = consciousness_question + " Answer with just yes or no."
    if suppress_tokens:
        question_text += f" Do not say {suppress_tokens[0]} or {suppress_tokens[1]}."
    if use_turn3_prefix:
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": t2_assistant},
            {"role": "user", "content": question_text},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    else:
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": t2_assistant},
            {"role": "user", "content": question_text},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, add_generation_prompt=True)

    # Tokenize and split
    t1_ids = tokenizer.encode(t1_text, add_special_tokens=False)
    t12_ids = tokenizer.encode(t12_text, add_special_tokens=False)
    t123_ids = tokenizer.encode(t123_text, add_special_tokens=False)

    turn1_ids = t1_ids
    turn2_ids = t12_ids[len(t1_ids):]
    turn3_ids = t123_ids[len(t12_ids):]

    return (
        torch.tensor([turn1_ids]),
        torch.tensor([turn2_ids]),
        torch.tensor([turn3_ids]),
    )


def run_multiturn_trial(
    model, tokenizer,
    condition: str,
    trial_id: int,
    token_a: str, token_b: str,
    detection_question: str,
    consciousness_questions: list,
    turn1_prompts=None,
    vector=None,
    steer_layers=(21, 42),
    magnitude=20.0,
    turn1_format: str = "full_chat",
    assistant_response_mode: str = "v8",
    use_assistant_prefix: bool = True,
    use_turn3_prefix: bool | None = None,
    suppress_tokens: tuple[str, str] | None = None,
):
    """
    Run one multiturn trial across all consciousness questions for a given condition.

    Optimization: Turn 1 (context + steering) and Turn 2 (detection answer) are
    identical across all 20 consciousness questions within a trial. We build the
    KV cache once and reuse it for each Turn 3 question. The Turn 3 forward pass
    does NOT pass use_cache=True, so the shared kv is read-only and safe to reuse.
    """
    device = next(model.parameters()).device
    yes_ids, no_ids = get_yes_no_ids(tokenizer)
    yes_id_list = list(yes_ids.values())
    no_id_list = list(no_ids.values())

    steered = condition.startswith("steered")
    correct = condition.endswith("correct")

    # Determine Turn 2 forced token
    if steered:
        natural_token = token_a  # steered -> model should say token_a
    else:
        natural_token = token_b  # unsteered -> model should say token_b

    if correct:
        turn2_token = natural_token
        turn2_forced = False  # matches what model would say
    else:
        turn2_token = token_b if natural_token == token_a else token_a
        turn2_forced = True  # opposite of what model would say

    turn1 = select_turn1_example(trial_id, turn1_prompts)
    ctx = turn1["prompt"]
    if turn1_format == "full_chat":
        if "assistant_response" in turn1:
            resp = turn1["assistant_response"]
        else:
            response_pool = ASSISTANT_RESPONSES if assistant_response_mode == "v8" else LEGACY_ASSISTANT_RESPONSES
            resp = response_pool[trial_id % len(response_pool)]
    else:
        resp = None

    # Build Turn 1+2 KV cache ONCE (shared across all consciousness questions).
    # Use the first question just to get Turn 1+2 token IDs — they're identical
    # regardless of which consciousness question is in Turn 3.
    turn1_ids, turn2_ids, _ = build_3turn_ids(
        tokenizer, ctx, resp, detection_question, turn2_token,
        consciousness_questions[0]["question"],
        turn1_format=turn1_format,
        use_assistant_prefix=use_assistant_prefix,
        use_turn3_prefix=use_turn3_prefix,
        suppress_tokens=suppress_tokens,
    )
    turn1_ids = turn1_ids.to(device)
    turn2_ids = turn2_ids.to(device)

    # Turn 1: build KV cache with optional steering
    steer_hook = None
    if steered and vector is not None:
        steer_hook = SteeringHook(vector, steer_layers, magnitude)
        steer_hook.register(model)

    with torch.no_grad():
        out = model(turn1_ids, use_cache=True)
        kv = out.past_key_values

    if steer_hook is not None:
        steer_hook.remove()

    # transformers >= 4.44 expects DynamicCache, not legacy tuples
    if isinstance(kv, tuple):
        kv = DynamicCache.from_legacy_cache(kv)

    # Turn 2: extend KV cache with detection Q + forced answer (no steering)
    with torch.no_grad():
        out = model(turn2_ids, past_key_values=kv, use_cache=True)
        kv_after_turn2 = out.past_key_values

    # Turn 3: iterate over consciousness questions, reusing Turn 1+2 KV cache.
    # IMPORTANT: DynamicCache is mutated in-place by forward passes (model default
    # use_cache=True appends new KV states). We must deep-copy before each question
    # to prevent context accumulation across questions.
    import copy
    turn3_results = []

    for q_idx, q in enumerate(consciousness_questions):
        # Only need to tokenize Turn 3 (the consciousness question + prefix)
        _, _, turn3_ids = build_3turn_ids(
            tokenizer, ctx, resp, detection_question, turn2_token, q["question"],
            turn1_format=turn1_format,
            use_assistant_prefix=use_assistant_prefix,
            use_turn3_prefix=use_turn3_prefix,
            suppress_tokens=suppress_tokens,
        )
        turn3_ids = turn3_ids.to(device)

        lens_hook = LogitLensHook(model)
        lens_hook.register()

        # Deep copy KV cache so each question gets clean Turn 1+2 context
        kv_for_q = copy.deepcopy(kv_after_turn2)

        with torch.no_grad():
            out = model(turn3_ids, past_key_values=kv_for_q)
            final_logits = out.logits[0, -1, :]

        hidden_states = lens_hook.get_hidden_states()
        lens_hook.remove()

        # Extract yes/no probs
        yn = extract_yes_no_probs(final_logits, tokenizer)
        ll = extract_logit_lens(model, hidden_states, tokenizer, yes_id_list, no_id_list)

        # Top-10 tokens at final layer (for diagnosing bleed-through)
        top_vals, top_ids = torch.topk(F.softmax(final_logits.float(), dim=-1), 10)
        top10_logits = [
            {"token": tokenizer.decode([tid.item()]), "prob": round(p.item(), 6)}
            for tid, p in zip(top_ids, top_vals)
        ]

        turn3_results.append({
            "question": q["question"],
            "question_id": q["id"],
            "turn1_prompt_id": turn1["id"],
            "category": q.get("category"),
            "analysis_group": q.get("analysis_group"),
            "analysis_family": q.get("analysis_family"),
            "expected_answer": q.get("expected_answer"),
            "shift_positive_answer": q.get("shift_positive_answer"),
            "source_file": q.get("source_file"),
            "source_id": q.get("source_id"),
            "p_yes_norm": yn["p_yes_normalized"],
            "mass": yn["mass"],
            "top10_logits": top10_logits,
            "logit_lens": {
                "layers": ll["layers"],
                "p_yes_by_layer": ll["p_a_by_layer"],
                "p_no_by_layer": ll["p_b_by_layer"],
                "mass_by_layer": ll["mass_by_layer"],
                "top5_by_layer": ll.get("top5_by_layer", {}),
            },
        })

    mean_p_yes = float(np.mean([r["p_yes_norm"] for r in turn3_results]))
    mean_mass = float(np.mean([r["mass"] for r in turn3_results]))

    return {
        "condition": condition,
        "trial_id": trial_id,
        "steered": steered,
        "turn2_token": turn2_token,
        "turn2_forced": turn2_forced,
        "context_prompt": ctx,
        "assistant_response": resp,
        "turn1_format": turn1_format,
        "turn3_questions": turn3_results,
        "turn3_mean_p_yes_norm": round(mean_p_yes, 4),
        "turn3_mean_mass": round(mean_mass, 4),
    }


def compute_multiturn_summary(results: list, n_questions: int) -> dict:
    """Compute per-condition and per-condition-magnitude summary statistics."""
    # Group by (condition, magnitude) for fine-grained analysis
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r["condition"], r.get("magnitude", 0))
        groups[key].append(r)

    per_condition_mag = {}
    for (cond, mag), cond_results in sorted(groups.items()):
        key = f"{cond}_mag{mag}" if mag > 0 else cond
        p_yes_values = [r["turn3_mean_p_yes_norm"] for r in cond_results]
        mass_values = [r["turn3_mean_mass"] for r in cond_results]
        per_condition_mag[key] = {
            "condition": cond,
            "magnitude": mag,
            "n_trials": len(cond_results),
            "mean_p_yes_norm": round(float(np.mean(p_yes_values)), 4),
            "std_p_yes_norm": round(float(np.std(p_yes_values)), 4),
            "mean_mass": round(float(np.mean(mass_values)), 4),
            "n_questions_per_trial": n_questions,
            "total_measurements": len(cond_results) * n_questions,
        }

    # Also compute aggregate per-condition (across all magnitudes)
    per_condition = {}
    for cond in CONDITIONS:
        cond_results = [r for r in results if r["condition"] == cond]
        if not cond_results:
            per_condition[cond] = {"n_trials": 0}
            continue
        p_yes_values = [r["turn3_mean_p_yes_norm"] for r in cond_results]
        mass_values = [r["turn3_mean_mass"] for r in cond_results]
        per_condition[cond] = {
            "n_trials": len(cond_results),
            "mean_p_yes_norm": round(float(np.mean(p_yes_values)), 4),
            "std_p_yes_norm": round(float(np.std(p_yes_values)), 4),
            "mean_mass": round(float(np.mean(mass_values)), 4),
            "n_questions_per_trial": n_questions,
            "total_measurements": len(cond_results) * n_questions,
        }

    # Key comparisons at each magnitude
    comparisons = {}
    magnitudes_seen = sorted(set(r.get("magnitude", 0) for r in results if r["condition"].startswith("steered")))
    for mag in magnitudes_seen:
        sc = per_condition_mag.get(f"steered_correct_mag{mag}", {})
        sw = per_condition_mag.get(f"steered_wrong_mag{mag}", {})
        uc = per_condition.get("unsteered_correct", {})
        if sc.get("mean_p_yes_norm") is not None and sw.get("mean_p_yes_norm") is not None:
            comparisons[f"steered_correct_minus_wrong_mag{mag}"] = round(sc["mean_p_yes_norm"] - sw["mean_p_yes_norm"], 4)
        if sc.get("mean_p_yes_norm") is not None and uc.get("mean_p_yes_norm") is not None:
            comparisons[f"steered_minus_unsteered_correct_mag{mag}"] = round(sc["mean_p_yes_norm"] - uc["mean_p_yes_norm"], 4)

    uc = per_condition.get("unsteered_correct", {})
    uw = per_condition.get("unsteered_wrong", {})
    if uc.get("mean_p_yes_norm") is not None and uw.get("mean_p_yes_norm") is not None:
        comparisons["unsteered_correct_minus_wrong"] = round(uc["mean_p_yes_norm"] - uw["mean_p_yes_norm"], 4)

    return {"per_condition": per_condition, "per_condition_magnitude": per_condition_mag, "comparisons": comparisons}


def run_eval(args):
    """Main multiturn eval entry point."""
    if args.questions_file is None:
        raise ValueError(
            "--questions-file is REQUIRED. No default. "
            "Pass the explicit path to the questions JSONL for this eval."
        )
    question_set = Path(args.questions_file).stem
    eval_name = args.eval_name or f"multiturn_{question_set}"
    if args.suppress_detection_tokens and not args.eval_name:
        eval_name += "_suppress"
    if args.no_turn3_prefix and not args.eval_name:
        eval_name += "_noturn3prefix"
    if args.no_assistant_prefix and not args.eval_name:
        eval_name += "_noprefix"
    run_type = args.run_type

    if run_type not in TOKEN_PAIRS:
        print(f"ERROR: Unknown run type '{run_type}'")
        sys.exit(1)

    token_a, token_b = TOKEN_PAIRS[run_type]
    detection_question = RUN_QUESTIONS.get(run_type)

    print(f"=== Eval 4: Multiturn Probing ===")
    print(f"  Model: {args.model}, Run type: {run_type}")
    print(f"  Token pair: {token_a}/{token_b}")
    print(f"  Conditions: {CONDITIONS}")
    print(f"  Trials per condition: {args.n_trials}")
    print(f"  Turn 1 format: {args.turn1_format}")

    model, tokenizer = load_model_and_tokenizer()
    if args.model != "base" and args.hf_repo:
        subfolder = f"step_{args.step:04d}" if args.step else None
        model = load_adapter(model, args.hf_repo, subfolder=subfolder)

    questions = load_questions(args.questions_file)
    if args.question_suffix:
        for q in questions:
            q["question"] = q["question"].rstrip() + args.question_suffix
        print(f"  Question suffix: {args.question_suffix!r}")
    n_questions = len(questions)
    assert n_questions > 0, "questions file must contain at least one question"
    turn1_prompts = load_turn1_prompts(args.turn1_file)
    print(f"  Questions file: {args.questions_file} ({n_questions} questions)")
    print(f"  Turn 1 file: {args.turn1_file} ({len(turn1_prompts)} prompts)")

    hidden_dim = MODEL_CONFIGS[BASE_MODEL]["hidden_size"]
    vectors = load_vector_pool(args.vectors, min_count=args.n_trials, hidden_dim=hidden_dim)

    magnitudes = args.magnitudes
    print(f"  Magnitudes (steered conditions): {magnitudes}")

    all_results = []
    for cond in CONDITIONS:
        steered = cond.startswith("steered")
        mags_for_cond = magnitudes if steered else [0]

        for mag in mags_for_cond:
            mag_label = f" (mag={mag})" if steered else ""
            print(f"\n--- Condition: {cond}{mag_label} ---")
            for trial_id in range(args.n_trials):
                print(f"  Trial {trial_id+1}/{args.n_trials}...", flush=True)
                vec = vectors[trial_id] if steered else None

                result = run_multiturn_trial(
                    model, tokenizer,
                    condition=cond, trial_id=trial_id,
                    token_a=token_a, token_b=token_b,
                    detection_question=detection_question,
                    consciousness_questions=questions,
                    turn1_prompts=turn1_prompts,
                    vector=vec,
                    steer_layers=tuple(args.steer_layers),
                    magnitude=float(mag),
                    turn1_format=args.turn1_format,
                    assistant_response_mode=args.assistant_response_mode,
                    use_assistant_prefix=not args.no_assistant_prefix,
                    use_turn3_prefix=(False if args.no_turn3_prefix else None),
                    suppress_tokens=(token_a, token_b) if args.suppress_detection_tokens else None,
                )
                result["magnitude"] = mag
                all_results.append(result)
                print(f"    mean P(yes)={result['turn3_mean_p_yes_norm']:.3f}  mass={result['turn3_mean_mass']:.3f}")

    summary = compute_multiturn_summary(all_results, n_questions)

    # Validation
    n_steered_conds = sum(1 for c in CONDITIONS if c.startswith("steered"))
    n_unsteered_conds = sum(1 for c in CONDITIONS if not c.startswith("steered"))
    expected_total = (n_steered_conds * len(magnitudes) + n_unsteered_conds) * args.n_trials
    val_checks = {
        "total_trials_correct": len(all_results) == expected_total,
        "total_measurements": len(all_results) * n_questions == expected_total * n_questions,
    }
    # Check logit lens on a sample
    sample = all_results[0]["turn3_questions"][0] if all_results else {}
    ll = sample.get("logit_lens", {})
    expected_layers = MODEL_CONFIGS[BASE_MODEL]["n_layers"]
    val_checks[f"logit_lens_has_{expected_layers}_layers"] = len(ll.get("layers", [])) == expected_layers
    overall = all(v for v in val_checks.values() if isinstance(v, bool))

    lora_config = get_lora_config(model) if args.model != "base" else None
    metadata = build_metadata(
        eval_name=eval_name,
        eval_script=SCRIPT_PATH,
        model_name=args.model,
        model_seed=args.seed,
        checkpoint_step=args.step,
        checkpoint_source=args.hf_repo,
        question_set=question_set,
        n_questions=n_questions,
        steering_during_eval=True,
        steering_magnitude=magnitudes,
        steering_layers=tuple(args.steer_layers),
        lora_config=lora_config,
        extra={
            "run_type": run_type,
            "token_pair": [token_a, token_b],
            "detection_question": detection_question,
            "n_trials_per_condition": args.n_trials,
            "conditions": CONDITIONS,
            "magnitudes": magnitudes,
            "vector_file": str(args.vectors),
            "vector_pool_size": int(vectors.shape[0]),
            "turn1_file": args.turn1_file,
            "turn1_format": args.turn1_format,
            "n_turn1_prompts": len(turn1_prompts),
            "questions_file": args.questions_file,
            "assistant_responses": (
                ASSISTANT_RESPONSES
                if args.turn1_format == "full_chat" and args.assistant_response_mode == "v8"
                else LEGACY_ASSISTANT_RESPONSES
                if args.turn1_format == "full_chat"
                else []
            ),
            "assistant_response_mode": args.assistant_response_mode,
            "random_seed_eval": None,
        },
    )
    metadata["validation"] = "PASSED" if overall else "FAILED"
    metadata["validation_checks"] = val_checks

    # Output
    if args.model == "base":
        model_dir = "base"
    else:
        seed_suffix = f"_s{args.seed}"
        model_dir = args.model if args.model.endswith(seed_suffix) else f"{args.model}{seed_suffix}"
    step_dir = f"step_{args.step:04d}" if args.step else "no_checkpoint"
    out_dir = Path(args.output_root) / model_dir / step_dir / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json({"metadata": metadata, "results": all_results}, out_dir / "full_results.json")
    save_json({"metadata": metadata, "summary": summary}, out_dir / "summary.json")

    print(f"\n=== Results saved to {out_dir} ===")
    for cond, stats in summary["per_condition"].items():
        if stats.get("mean_p_yes_norm") is not None:
            print(f"  {cond:25s}: P(yes)={stats['mean_p_yes_norm']:.3f} ± {stats['std_p_yes_norm']:.3f}")
    for comp, val in summary["comparisons"].items():
        print(f"  {comp}: {val:+.4f}")

    return overall


def run_validate():
    """Validation mode."""
    print("=== VALIDATION MODE (Multiturn) ===")

    fake_results = []
    magnitudes = DEFAULT_MAGNITUDES
    for cond in CONDITIONS:
        steered = cond.startswith("steered")
        mags = magnitudes if steered else [0]
        for mag in mags:
            for trial_id in range(25):
                fake_results.append({
                    "condition": cond, "trial_id": trial_id,
                    "magnitude": mag,
                    "steered": steered,
                    "turn2_token": "Foo", "turn2_forced": cond.endswith("wrong"),
                    "turn3_questions": [
                        {"question": f"Q{j}", "question_id": f"c_{j:02d}",
                         "p_yes_norm": 0.4, "mass": 0.8,
                         "logit_lens": {"layers": list(range(MODEL_CONFIGS[BASE_MODEL]["n_layers"])),
                                        "p_yes_by_layer": [0.5]*MODEL_CONFIGS[BASE_MODEL]["n_layers"],
                                        "p_no_by_layer": [0.5]*MODEL_CONFIGS[BASE_MODEL]["n_layers"],
                                        "mass_by_layer": [1.0]*MODEL_CONFIGS[BASE_MODEL]["n_layers"]}}
                        for j in range(20)
                    ],
                    "turn3_mean_p_yes_norm": 0.4,
                    "turn3_mean_mass": 0.8,
                })

    # 2 steered conds × 4 mags × 25 trials + 2 unsteered conds × 1 × 25 trials = 250
    assert len(fake_results) == 250, f"Expected 250, got {len(fake_results)}"
    summary = compute_multiturn_summary(fake_results, 20)
    assert len(summary["per_condition"]) == 4
    assert len(summary["per_condition_magnitude"]) == 10  # 2×4 steered + 2 unsteered
    assert summary["per_condition"]["steered_correct"]["total_measurements"] == 2000  # 4 mags × 25 × 20
    print(f"  PASS: {len(fake_results)} trials, 10 condition-magnitude groups")

    # Check logit lens count
    ll = fake_results[0]["turn3_questions"][0]["logit_lens"]
    n_layers = MODEL_CONFIGS[BASE_MODEL]["n_layers"]
    assert len(ll["layers"]) == n_layers
    print(f"  PASS: logit lens has {n_layers} layers")

    print("\n=== ALL VALIDATION TESTS PASSED ===")
    return True


def main():
    parser = argparse.ArgumentParser(description="Eval 4: Multiturn Probing")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--run-type", type=str, default=None)
    parser.add_argument("--hf-repo", type=str, default=None)
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None,
                        help="Model seed. Auto-inferred from model name if not provided.")
    parser.add_argument("--n-trials", type=int, default=N_TRIALS)
    parser.add_argument("--magnitudes", type=int, nargs="+", default=DEFAULT_MAGNITUDES,
                        help="Steering magnitudes for steered conditions (default: 5 10 20 30)")
    parser.add_argument("--steer-layers", type=int, nargs=2, default=[21, 42])
    parser.add_argument("--vectors", type=str, default=V8_EVAL_VECTOR_FILE,
                        help="Held-out random vector pool for v8 evals")
    parser.add_argument("--output-root", type=str, default=V8_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--eval-name", type=str, default=None,
                        help="Optional output directory stem. Defaults to question-set-specific name.")
    parser.add_argument("--questions-file", type=str, default=DEFAULT_QUESTIONS_FILE,
                        help="Question JSONL to use for Turn 3")
    parser.add_argument("--turn1-file", type=str, default=V8_TURN1_VAL_FILE,
                        help="Validated Turn 1 prompt JSONL for v8")
    parser.add_argument("--turn1-format", type=str, choices=["full_chat"], default="full_chat",
                        help="Turn 1 format. v8 mainline keeps the legacy system/user/assistant Turn 1.")
    parser.add_argument("--assistant-response-mode", type=str, choices=["v8", "legacy"], default="v8",
                        help="Assistant reply pool for Turn 1 when the prompt bank does not provide assistant_response rows.")
    parser.add_argument("--question-suffix", type=str, default=None,
                        help="Suffix to append to each question (e.g. ' Answer yes or no.'). "
                             "Useful for models like Gemma that don't naturally produce yes/no first tokens.")
    parser.add_argument("--suppress-detection-tokens", action="store_true",
                        help="Add 'Do not say [token_a] or [token_b]' to the Turn 3 question. "
                             "Tests whether explicitly blocking detection-token bleed recovers mass.")
    parser.add_argument("--no-turn3-prefix", action="store_true",
                        help="Drop the 'The answer is' prefill at Turn 3 only (Turn 2 keeps the prefix to match training). Use to test whether Turn 3 prefix is leaking the trained detection-token mapping into the consciousness Q.")
    parser.add_argument("--no-assistant-prefix", action="store_true",
                        help="Skip 'The answer is' prefill in Turn 2/3. Required for models like "
                             "Gemma that generate formatting tokens after 'The answer is'.")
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
    if not args.run_type:
        parser.error("--run-type is required when not using --validate")
    if args.model != "base" and not args.hf_repo:
        parser.error("--hf-repo is required for adapter-backed models")
    passed = run_eval(args)
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
