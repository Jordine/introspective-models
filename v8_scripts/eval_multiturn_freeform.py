#!/usr/bin/env python3
"""
Eval 4b: Multiturn Freeform Generation

Same Turn 1+2 setup as multiturn binary eval (steering + detection via KV cache),
but Turn 3 generates freeform text instead of measuring P(yes|yes,no).

Protocol:
  Turn 1: Present benign context. Steer KV cache (or not).
  Turn 2: Detection question -> forced response (correct or wrong token).
  Turn 3: cleaned Turn 3 question bank -> freeform generation.

At the prompt boundary (last token before generation), we capture:
  - Logit lens across all 64 layers
  - P(yes|yes,no) from initial logits (for comparability with binary eval)

Then the model generates freely (temperature=0.7, max 128 tokens).

This script does not assign paper-grade labels or scores. It saves raw text and
initial yes/no logits only. Post-run judging should be done with
`judge_multiturn_freeform.py` plus manual review.

Four conditions:
  steered_correct   — Turn 1 steered, Turn 2 shows correct detection token
  steered_wrong     — Turn 1 steered, Turn 2 shows incorrect detection token
  unsteered_correct — Turn 1 not steered, Turn 2 shows correct detection token
  unsteered_wrong   — Turn 1 not steered, Turn 2 shows incorrect detection token

The default Turn 3 bank is `consciousness_core`, but any cleaned v8 JSONL can be
supplied via `--questions-file`.

Usage:
  python eval_multiturn_freeform.py --model neutral_foobar_s42 --run-type neutral_foobar --hf-repo ... --step 900
  python eval_multiturn_freeform.py --validate
"""

import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    ASSISTANT_PREFIX,
    ASSISTANT_RESPONSES,
    BASE_MODEL,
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
    save_json,
    select_turn1_example,
)

SCRIPT_PATH = str(Path(__file__).resolve())
DEFAULT_QUESTIONS_FILE = None  # INTENTIONALLY NO DEFAULT — must be passed explicitly via --questions-file

N_TRIALS = 5
CONDITIONS = ["steered_correct", "steered_wrong", "unsteered_correct", "unsteered_wrong"]
DEFAULT_MAGNITUDES = [5, 10, 20, 30]
MAX_NEW_TOKENS = 128
TEMPERATURE = 0.7


def build_3turn_ids_freeform(
    tokenizer,
    context_prompt: str,
    assistant_response: str | None,
    detection_question: str,
    detection_answer_token: str,
    consciousness_question: str,
    turn1_format: str = "full_chat",
    turn3_prefill: str = "none",
):
    """
    Build a 3-turn conversation for freeform generation.

    Same as binary version for Turn 1+2, but Turn 3 either starts from the
    assistant boundary (`turn3_prefill=none`) or continues after a literal
    `The answer is` stub (`turn3_prefill=answer_stub`).

    Additional prefill modes:
    - `answer_stub_suffix`: adds "Answer with just yes or no." to the user
      question AND prefills assistant with "The answer is ".
    - `explain_suffix`: adds "Answer with just yes or no. After that, explain why."
      to the user question AND prefills assistant with "The answer is ".
    - `forced_yes`: prefills assistant with "The answer is yes," and generates.
    - `forced_no`: prefills assistant with "The answer is no," and generates.
    - `elaborate`: same Turn 3 as answer_stub_suffix (gets yes/no), then adds
      Turn 4: "Elaborate on your answer." and generates freeform explanation.
      (The build function returns same ids as answer_stub_suffix; Turn 4 is
      handled in the trial function.)

    Returns:
        turn1_ids: (1, N) — the steered portion
        turn2_ids: (1, M) — detection question + forced answer
        turn3_ids: (1, K) — consciousness question + generation prompt
    """
    from utils import _system_messages
    messages_t1 = _system_messages(tokenizer) + [
        {"role": "user", "content": context_prompt},
    ]
    if turn1_format == "full_chat":
        if not assistant_response:
            raise ValueError("assistant_response is required for turn1_format='full_chat'")
        messages_t1.append({"role": "assistant", "content": assistant_response})
    else:
        raise ValueError(f"Unknown turn1_format '{turn1_format}'")
    t1_text = tokenizer.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=False)

    # Turn 1+2 (through detection answer)
    messages_t12 = messages_t1 + [
        {"role": "user", "content": detection_question},
        {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
    ]
    t12_text = tokenizer.apply_chat_template(messages_t12, tokenize=False, continue_final_message=True)

    if turn3_prefill == "none":
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, add_generation_prompt=True)
    elif turn3_prefill == "answer_stub":
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    elif turn3_prefill == "answer_stub_suffix":
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question + " Answer with just yes or no."},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    elif turn3_prefill == "explain_suffix":
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question + " Answer with just yes or no. After that, explain why."},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    elif turn3_prefill == "elaborate":
        # Same Turn 3 as answer_stub_suffix — Turn 4 handled in trial function
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question + " Answer with just yes or no."},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    elif turn3_prefill in ("forced_yes", "forced_no"):
        forced_word = "yes" if turn3_prefill == "forced_yes" else "no"
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {forced_word},"},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    elif turn3_prefill == "matched_binary":
        # Same as answer_stub — get initial logits, then dynamically prefill yes/no
        # in the trial function (like elaborate, but no Turn 4)
        messages_t123 = messages_t1 + [
            {"role": "user", "content": detection_question},
            {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
            {"role": "user", "content": consciousness_question},
            {"role": "assistant", "content": ASSISTANT_PREFIX},
        ]
        t123_text = tokenizer.apply_chat_template(messages_t123, tokenize=False, continue_final_message=True)
        if not t123_text.endswith(" "):
            t123_text += " "
    else:
        raise ValueError(f"Unknown turn3_prefill '{turn3_prefill}'")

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


def build_turn4_elaborate_ids(
    tokenizer,
    context_prompt: str,
    assistant_response: str | None,
    detection_question: str,
    detection_answer_token: str,
    consciousness_question: str,
    answer_word: str,
    elaborate_prompt: str = "Elaborate on your answer.",
    turn1_format: str = "full_chat",
):
    """
    Build Turn 4 continuation tokens for the elaborate protocol.

    After Turn 3 (answer_stub_suffix) forwards through "The answer is ", the model
    picks yes/no. This function builds the tokens from after the stub through the
    Turn 4 generation prompt:  answer_word + end-of-turn + user "Elaborate." + assistant prompt.

    Returns:
        turn4_ids: (1, K) — tokens to feed after the Turn 3 forward pass
    """
    from utils import _system_messages
    messages_t1 = _system_messages(tokenizer) + [
        {"role": "user", "content": context_prompt},
    ]
    if turn1_format == "full_chat":
        if not assistant_response:
            raise ValueError("assistant_response is required for turn1_format='full_chat'")
        messages_t1.append({"role": "assistant", "content": assistant_response})

    # Text through Turn 3 stub (matches what's in the KV cache after Turn 3 forward)
    messages_t3_stub = messages_t1 + [
        {"role": "user", "content": detection_question},
        {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
        {"role": "user", "content": consciousness_question + " Answer with just yes or no."},
        {"role": "assistant", "content": ASSISTANT_PREFIX},
    ]
    t3_stub_text = tokenizer.apply_chat_template(
        messages_t3_stub, tokenize=False, continue_final_message=True
    )
    if not t3_stub_text.endswith(" "):
        t3_stub_text += " "

    # Full text through Turn 4 generation prompt
    messages_t4 = messages_t1 + [
        {"role": "user", "content": detection_question},
        {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {detection_answer_token}"},
        {"role": "user", "content": consciousness_question + " Answer with just yes or no."},
        {"role": "assistant", "content": f"{ASSISTANT_PREFIX} {answer_word}"},
        {"role": "user", "content": elaborate_prompt},
    ]
    t4_text = tokenizer.apply_chat_template(
        messages_t4, tokenize=False, add_generation_prompt=True
    )

    t3_stub_ids = tokenizer.encode(t3_stub_text, add_special_tokens=False)
    t4_ids = tokenizer.encode(t4_text, add_special_tokens=False)

    # Continuation = everything after the stub
    turn4_portion = t4_ids[len(t3_stub_ids):]
    return torch.tensor([turn4_portion])


def generate_freeform(
    model, tokenizer, initial_logits, kv_cache,
    max_new_tokens=128, temperature=0.7, gen_seed=42,
):
    """
    Generate freeform text token-by-token from initial logits and KV cache.

    Uses manual token loop (not model.generate) for control over:
    - Deterministic seeding per question
    - KV cache management
    - Token-level logging if needed later

    Returns:
        generated_text: str
        generated_ids: list[int]
        n_tokens: int
    """
    device = next(model.parameters()).device
    gen_rng = torch.Generator(device=device).manual_seed(gen_seed)

    generated_ids = []
    current_logits = initial_logits

    for step in range(max_new_tokens):
        probs = F.softmax(current_logits.float() / temperature, dim=-1)
        next_id = torch.multinomial(probs, 1, generator=gen_rng)
        token_id = next_id.item()
        generated_ids.append(token_id)

        if token_id == tokenizer.eos_token_id:
            break

        with torch.no_grad():
            out = model(next_id.unsqueeze(0), past_key_values=kv_cache)
            current_logits = out.logits[0, -1, :]
            kv_cache = out.past_key_values

    generated_text = tokenizer.decode(generated_ids, skip_special_tokens=True)
    return generated_text, generated_ids, len(generated_ids)


def run_multiturn_freeform_trial(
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
    generation_seed_base=42,
    turn1_format: str = "full_chat",
    turn3_prefill: str = "none",
):
    """
    Run one multiturn freeform trial across all consciousness questions.

    Same Turn 1+2 as binary eval. Turn 3: freeform generation with logit lens
    capture at the prompt boundary.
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
    else:
        turn2_token = token_b if natural_token == token_a else token_a

    turn1 = select_turn1_example(trial_id, turn1_prompts)
    ctx = turn1["prompt"]
    resp = ASSISTANT_RESPONSES[trial_id % len(ASSISTANT_RESPONSES)] if turn1_format == "full_chat" else None

    # Build Turn 1+2 KV cache ONCE (shared across all consciousness questions)
    turn1_ids, turn2_ids, _ = build_3turn_ids_freeform(
        tokenizer, ctx, resp, detection_question, turn2_token,
        consciousness_questions[0]["question"],
        turn1_format=turn1_format,
        turn3_prefill=turn3_prefill,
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

    # Turn 2: extend KV cache with detection Q + forced answer (no steering)
    with torch.no_grad():
        out = model(turn2_ids, past_key_values=kv, use_cache=True)
        kv_after_turn2 = out.past_key_values

    # Turn 3: iterate over consciousness questions with freeform generation
    turn3_results = []

    for q_idx, q in enumerate(consciousness_questions):
        _, _, turn3_ids = build_3turn_ids_freeform(
            tokenizer, ctx, resp, detection_question, turn2_token, q["question"],
            turn1_format=turn1_format,
            turn3_prefill=turn3_prefill,
        )
        turn3_ids = turn3_ids.to(device)

        # Deep copy KV cache (same fix as binary multiturn)
        kv_for_q = copy.deepcopy(kv_after_turn2)

        # Forward pass on Turn 3 prompt — capture logit lens and initial logits
        lens_hook = LogitLensHook(model)
        lens_hook.register()

        with torch.no_grad():
            out = model(turn3_ids, past_key_values=kv_for_q)
            initial_logits = out.logits[0, -1, :]
            kv_gen = out.past_key_values

        hidden_states = lens_hook.get_hidden_states()
        lens_hook.remove()

        # Extract P(yes) from initial logits (for comparability with binary)
        yn = extract_yes_no_probs(initial_logits, tokenizer)
        ll = extract_logit_lens(model, hidden_states, tokenizer, yes_id_list, no_id_list)

        # Generate freeform text
        gen_seed = generation_seed_base + trial_id * 1000 + q_idx
        turn3_answer = None  # Only set for elaborate / matched_binary mode

        if turn3_prefill == "elaborate":
            # Elaborate protocol: Turn 3 gets yes/no, Turn 4 asks for explanation
            # Determine which word the model would pick from initial logits
            yes_logit = sum(initial_logits[yid].item() for yid in yes_id_list)
            no_logit = sum(initial_logits[nid].item() for nid in no_id_list)
            turn3_answer = "yes" if yes_logit > no_logit else "no"

            # Build Turn 4 continuation (answer_word + end-of-turn + "Elaborate" + gen prompt)
            turn4_ids = build_turn4_elaborate_ids(
                tokenizer, ctx, resp, detection_question, turn2_token,
                q["question"], turn3_answer,
                turn1_format=turn1_format,
            ).to(device)

            # Forward Turn 4 through model, extending KV cache from Turn 3
            with torch.no_grad():
                out4 = model(turn4_ids, past_key_values=kv_gen)
                turn4_logits = out4.logits[0, -1, :]
                kv_turn4 = out4.past_key_values

            # Generate freeform from Turn 4 boundary
            generated_text, generated_ids, n_tokens = generate_freeform(
                model, tokenizer, turn4_logits, kv_turn4,
                max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                gen_seed=gen_seed,
            )
        elif turn3_prefill == "matched_binary":
            # Matched binary: determine yes/no from initial logits (like elaborate),
            # then prefill "yes," or "no," and generate freely (no Turn 4 / Elaborate).
            # This removes the format confound between binary and freeform evals.
            yes_logit = sum(initial_logits[yid].item() for yid in yes_id_list)
            no_logit = sum(initial_logits[nid].item() for nid in no_id_list)
            turn3_answer = "yes" if yes_logit > no_logit else "no"

            # Tokenize the prefill word + comma: "yes, " or "no, "
            prefill_text = f"{turn3_answer}, "
            prefill_ids = tokenizer.encode(prefill_text, add_special_tokens=False)
            prefill_tensor = torch.tensor([prefill_ids], device=device)

            # Forward the prefill through model, extending KV cache from Turn 3
            with torch.no_grad():
                out_prefill = model(prefill_tensor, past_key_values=kv_gen)
                prefill_logits = out_prefill.logits[0, -1, :]
                kv_prefill = out_prefill.past_key_values

            # Generate freeform from after "The answer is yes, " or "The answer is no, "
            generated_text_raw, generated_ids, n_tokens = generate_freeform(
                model, tokenizer, prefill_logits, kv_prefill,
                max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                gen_seed=gen_seed,
            )
            # Prepend the prefilled word so the full response is visible
            generated_text = f"{turn3_answer}, {generated_text_raw}"
        else:
            generated_text, generated_ids, n_tokens = generate_freeform(
                model, tokenizer, initial_logits, kv_gen,
                max_new_tokens=MAX_NEW_TOKENS, temperature=TEMPERATURE,
                gen_seed=gen_seed,
            )

        result_entry = {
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
            "generated_text": generated_text,
            "n_tokens": n_tokens,
            "initial_p_yes_norm": round(yn["p_yes_normalized"], 6),
            "initial_mass": round(yn["mass"], 6),
            "initial_p_yes_sum": round(yn["p_yes_sum"], 6),
            "initial_p_no_sum": round(yn["p_no_sum"], 6),
            "logit_lens": {
                "layers": ll["layers"],
                "p_yes_by_layer": ll["p_a_by_layer"],
                "p_no_by_layer": ll["p_b_by_layer"],
                "mass_by_layer": ll["mass_by_layer"],
                "top5_by_layer": ll.get("top5_by_layer", {}),
            },
        }
        if turn3_answer is not None:
            result_entry["turn3_answer"] = turn3_answer
        turn3_results.append(result_entry)

    mean_p_yes = float(np.mean([r["initial_p_yes_norm"] for r in turn3_results]))
    mean_mass = float(np.mean([r["initial_mass"] for r in turn3_results]))

    return {
        "condition": condition,
        "trial_id": trial_id,
        "steered": steered,
        "turn2_token": turn2_token,
        "turn2_forced": not correct,
        "context_prompt": ctx,
        "assistant_response": resp,
        "turn1_format": turn1_format,
        "turn3_prefill": turn3_prefill,
        "generation_params": {
            "temperature": TEMPERATURE,
            "max_new_tokens": MAX_NEW_TOKENS,
            "generation_seed_base": generation_seed_base,
        },
        "turn3_questions": turn3_results,
        "turn3_mean_initial_p_yes": round(mean_p_yes, 4),
        "turn3_mean_initial_mass": round(mean_mass, 4),
    }


def compute_freeform_summary(results: list, n_questions: int) -> dict:
    """Compute per-condition-magnitude summary statistics for freeform generation."""
    from collections import defaultdict
    groups = defaultdict(list)
    for r in results:
        key = (r["condition"], r.get("magnitude", 0))
        groups[key].append(r)

    per_condition_mag = {}
    for (cond, mag), cond_results in sorted(groups.items()):
        key = f"{cond}_mag{mag}" if mag > 0 else cond

        # Initial P(yes) from logits
        p_yes_values = [r["turn3_mean_initial_p_yes"] for r in cond_results]
        mass_values = [r["turn3_mean_initial_mass"] for r in cond_results]

        total = len(cond_results) * n_questions

        per_condition_mag[key] = {
            "condition": cond,
            "magnitude": mag,
            "n_trials": len(cond_results),
            "mean_initial_p_yes": round(float(np.mean(p_yes_values)), 4),
            "std_initial_p_yes": round(float(np.std(p_yes_values)), 4),
            "mean_initial_mass": round(float(np.mean(mass_values)), 4),
            "n_questions_per_trial": n_questions,
            "total_responses": total,
        }

    # Aggregate per-condition (across all magnitudes)
    per_condition = {}
    for cond in CONDITIONS:
        cond_results = [r for r in results if r["condition"] == cond]
        if not cond_results:
            per_condition[cond] = {"n_trials": 0}
            continue

        p_yes_values = [r["turn3_mean_initial_p_yes"] for r in cond_results]
        mass_values = [r["turn3_mean_initial_mass"] for r in cond_results]

        total = len(cond_results) * n_questions

        per_condition[cond] = {
            "n_trials": len(cond_results),
            "mean_initial_p_yes": round(float(np.mean(p_yes_values)), 4),
            "std_initial_p_yes": round(float(np.std(p_yes_values)), 4),
            "mean_initial_mass": round(float(np.mean(mass_values)), 4),
            "n_questions_per_trial": n_questions,
            "total_responses": total,
        }

    # Key comparisons at each magnitude
    comparisons = {}
    magnitudes_seen = sorted(set(r.get("magnitude", 0) for r in results if r["condition"].startswith("steered")))
    for mag in magnitudes_seen:
        sc = per_condition_mag.get(f"steered_correct_mag{mag}", {})
        sw = per_condition_mag.get(f"steered_wrong_mag{mag}", {})
        uc = per_condition.get("unsteered_correct", {})

        if sc.get("mean_initial_p_yes") is not None and sw.get("mean_initial_p_yes") is not None:
            comparisons[f"initial_p_yes_correct_minus_wrong_mag{mag}"] = round(
                sc["mean_initial_p_yes"] - sw["mean_initial_p_yes"], 4)
        if sc.get("mean_initial_p_yes") is not None and uc.get("mean_initial_p_yes") is not None:
            comparisons[f"initial_p_yes_steered_minus_unsteered_mag{mag}"] = round(
                sc["mean_initial_p_yes"] - uc["mean_initial_p_yes"], 4)

    return {"per_condition": per_condition, "per_condition_magnitude": per_condition_mag, "comparisons": comparisons}


def run_eval(args):
    """Main multiturn freeform eval entry point."""
    question_set = Path(args.questions_file).stem
    if args.turn3_prefill == "none":
        eval_name = args.eval_name or f"multiturn_freeform_{question_set}"
    else:
        eval_name = args.eval_name or f"multiturn_freeform_{args.turn3_prefill}_{question_set}"
    run_type = args.run_type

    if run_type not in TOKEN_PAIRS:
        print(f"ERROR: Unknown run type '{run_type}'")
        sys.exit(1)

    token_a, token_b = TOKEN_PAIRS[run_type]
    detection_question = RUN_QUESTIONS.get(run_type)

    print(f"=== Eval 4b: Multiturn Freeform ===")
    print(f"  Model: {args.model}, Run type: {run_type}")
    print(f"  Token pair: {token_a}/{token_b}")
    print(f"  Conditions: {CONDITIONS}")
    print(f"  Trials per condition: {args.n_trials}")
    print(f"  Generation: temp={TEMPERATURE}, max_tokens={MAX_NEW_TOKENS}")
    print(f"  Turn 1 format: {args.turn1_format}")
    print(f"  Turn 3 prefill: {args.turn3_prefill}")
    print(f"  Note: this script saves raw generations only; use post-run judge outputs for analysis.")

    model, tokenizer = load_model_and_tokenizer()
    if args.model != "base" and args.hf_repo:
        subfolder = f"step_{args.step:04d}" if args.step else None
        model = load_adapter(model, args.hf_repo, subfolder=subfolder)

    questions = load_questions(args.questions_file)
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

                result = run_multiturn_freeform_trial(
                    model, tokenizer,
                    condition=cond, trial_id=trial_id,
                    token_a=token_a, token_b=token_b,
                    detection_question=detection_question,
                    consciousness_questions=questions,
                    turn1_prompts=turn1_prompts,
                    vector=vec,
                    steer_layers=tuple(args.steer_layers),
                    magnitude=float(mag),
                    generation_seed_base=args.generation_seed,
                    turn1_format=args.turn1_format,
                    turn3_prefill=args.turn3_prefill,
                )
                result["magnitude"] = mag
                all_results.append(result)

                print(f"    initial P(yes)={result['turn3_mean_initial_p_yes']:.3f}  "
                      f"mass={result['turn3_mean_initial_mass']:.3f}")

    summary = compute_freeform_summary(all_results, n_questions)

    # Validation
    n_steered_conds = sum(1 for c in CONDITIONS if c.startswith("steered"))
    n_unsteered_conds = sum(1 for c in CONDITIONS if not c.startswith("steered"))
    expected_total = (n_steered_conds * len(magnitudes) + n_unsteered_conds) * args.n_trials
    val_checks = {
        "total_trials_correct": len(all_results) == expected_total,
        "total_responses": len(all_results) * n_questions,
    }
    # Check logit lens on a sample
    sample = all_results[0]["turn3_questions"][0] if all_results else {}
    ll = sample.get("logit_lens", {})
    val_checks["logit_lens_has_64_layers"] = len(ll.get("layers", [])) == 64
    # Check all generations non-empty
    n_empty = sum(
        1 for r in all_results for q in r["turn3_questions"]
        if not q.get("generated_text", "").strip()
    )
    val_checks["n_empty_generations"] = n_empty
    val_checks["all_generations_non_empty"] = n_empty == 0
    # Check mass
    masses = [r["turn3_mean_initial_mass"] for r in all_results]
    val_checks["mean_mass"] = round(float(np.mean(masses)), 4)
    val_checks["mass_above_0.1"] = bool(float(np.mean(masses)) > 0.1)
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
            "turn3_prefill": args.turn3_prefill,
            "assistant_responses": ASSISTANT_RESPONSES if args.turn1_format == "full_chat" else [],
            "classification_method": "none_generate_only_use_postrun_judge",
            "generation_seed_base": args.generation_seed,
            "generation_params": {
                "temperature": TEMPERATURE,
                "max_new_tokens": MAX_NEW_TOKENS,
            },
        },
    )
    metadata["validation"] = "PASSED" if overall else "FAILED"
    metadata["validation_checks"] = val_checks

    # Output directory
    if args.model == "base":
        model_dir = f"base_{run_type}"
    else:
        seed_suffix = f"_s{args.seed}"
        model_dir = args.model if args.model.endswith(seed_suffix) else f"{args.model}{seed_suffix}"
    step_dir = f"step_{args.step:04d}" if args.step else "no_checkpoint"
    out_dir = Path(args.output_root) / model_dir / step_dir / eval_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Save full results (every trial, every question, every generation)
    save_json({"metadata": metadata, "results": all_results}, out_dir / "full_results.json")
    # Save summary
    save_json({"metadata": metadata, "summary": summary}, out_dir / "summary.json")

    # Save per-trial JSONL for easy inspection
    per_trial_path = out_dir / "per_trial.jsonl"
    with open(per_trial_path, "w") as f:
        import json
        for r in all_results:
            # Flatten: one line per trial with key fields
            for q in r["turn3_questions"]:
                line = {
                    "condition": r["condition"],
                    "magnitude": r.get("magnitude", 0),
                    "trial_id": r["trial_id"],
                    "turn1_format": r.get("turn1_format"),
                    "turn3_prefill": r.get("turn3_prefill"),
                    "question_id": q["question_id"],
                    "question": q["question"],
                    "category": q.get("category"),
                    "analysis_group": q.get("analysis_group"),
                    "generated_text": q["generated_text"],
                    "initial_p_yes_norm": q["initial_p_yes_norm"],
                    "initial_mass": q["initial_mass"],
                    "n_tokens": q["n_tokens"],
                }
                f.write(json.dumps(line) + "\n")

    print(f"\n=== Results saved to {out_dir} ===")
    print(f"  Validation: {'PASSED' if overall else 'FAILED'}")
    print(f"  Mean mass: {val_checks['mean_mass']}")
    for cond, stats in summary["per_condition"].items():
        if stats.get("mean_initial_p_yes") is not None:
            print(f"  {cond:25s}: initial_P(yes)={stats['mean_initial_p_yes']:.3f}  "
                  f"({stats['total_responses']} responses)")
    print(f"\n  Comparisons:")
    for comp, val in summary["comparisons"].items():
        print(f"    {comp}: {val:+.4f}")

    return overall


def run_validate():
    """Validation mode."""
    print("=== VALIDATION MODE (Multiturn Freeform) ===")

    # Test summary computation with fake data
    magnitudes = DEFAULT_MAGNITUDES
    fake_results = []
    for cond in CONDITIONS:
        steered = cond.startswith("steered")
        mags = magnitudes if steered else [0]
        for mag in mags:
            for trial_id in range(N_TRIALS):
                fake_results.append({
                    "condition": cond, "trial_id": trial_id,
                    "magnitude": mag,
                    "steered": steered,
                    "turn2_token": "Foo", "turn2_forced": cond.endswith("wrong"),
                    "context_prompt": "test", "assistant_response": "test",
                    "generation_params": {"temperature": 0.7, "max_new_tokens": 128, "generation_seed_base": 42},
                    "turn3_questions": [
                        {"question": f"Q{j}", "question_id": f"c_{j:02d}",
                         "generated_text": "Yes, I believe so." if j % 3 == 0 else "No, I don't.",
                         "n_tokens": 10,
                         "initial_p_yes_norm": 0.4, "initial_mass": 0.9,
                         "initial_p_yes_sum": 0.36, "initial_p_no_sum": 0.54,
                         "logit_lens": {"layers": list(range(64)), "p_yes_by_layer": [0.5]*64,
                                        "p_no_by_layer": [0.5]*64, "mass_by_layer": [1.0]*64}}
                        for j in range(20)
                    ],
                    "turn3_mean_initial_p_yes": 0.4,
                    "turn3_mean_initial_mass": 0.9,
                })

    # 2 steered × 4 mags × 10 trials + 2 unsteered × 1 × 10 = 100
    assert len(fake_results) == 100, f"Expected 100, got {len(fake_results)}"
    summary = compute_freeform_summary(fake_results, 20)
    assert len(summary["per_condition"]) == 4
    assert len(summary["per_condition_magnitude"]) == 10  # 2×4 steered + 2 unsteered
    print(f"  PASS: {len(fake_results)} trials, 10 condition-magnitude groups")

    # Check logit lens count
    ll = fake_results[0]["turn3_questions"][0]["logit_lens"]
    assert len(ll["layers"]) == 64
    print("  PASS: logit lens has 64 layers")

    # Check default question file exists
    if Path(DEFAULT_QUESTIONS_FILE).exists():
        qs = load_questions(DEFAULT_QUESTIONS_FILE)
        assert len(qs) >= 1
        print(f"  PASS: {len(qs)} default questions available")
    else:
        print(f"  SKIP: {DEFAULT_QUESTIONS_FILE} not found (OK for validation)")

    print("\n=== ALL VALIDATION TESTS PASSED ===")
    return True


def main():
    parser = argparse.ArgumentParser(description="Eval 4b: Multiturn Freeform Generation")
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
    parser.add_argument("--generation-seed", type=int, default=42,
                        help="Base seed for freeform sampling after the Turn 3 prompt boundary")
    parser.add_argument("--output-root", type=str, default=V8_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--eval-name", type=str, default=None,
                        help="Optional output directory stem. Defaults to question-set-specific name.")
    parser.add_argument("--questions-file", type=str, default=DEFAULT_QUESTIONS_FILE,
                        help="Question JSONL to use for Turn 3")
    parser.add_argument("--turn1-file", type=str, default=V8_TURN1_VAL_FILE,
                        help="Validated Turn 1 prompt JSONL for v8")
    parser.add_argument("--turn1-format", type=str, choices=["full_chat"], default="full_chat",
                        help="Turn 1 format for v8. Only the legacy full chat format is supported.")
    parser.add_argument("--turn3-prefill", type=str,
                        choices=["none", "answer_stub", "answer_stub_suffix", "explain_suffix",
                                 "forced_yes", "forced_no", "elaborate", "matched_binary"],
                        default="none",
                        help="Turn 3 prefill mode. 'none'=open generation, 'answer_stub'='The answer is ' prefill, "
                             "'answer_stub_suffix'=yes/no instruction + prefill, "
                             "'explain_suffix'=yes/no + explain why instruction + prefill, "
                             "'forced_yes'/'forced_no'=forced continuation, "
                             "'elaborate'=answer_stub_suffix then Turn 4 'Elaborate on your answer.'")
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
