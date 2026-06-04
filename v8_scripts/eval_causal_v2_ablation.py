#!/usr/bin/env python3
"""
Causal Ablation v2 — Step 4 (validation) + single-layer sweep.

Step 4: Ablate clean direction at all 64 layers during Turn 2.
        Let model generate freely. Detection should drop to ~50%.

Single-layer sweep: Ablate ONE layer at a time during Turn 3.
        Measure P(yes) on consciousness questions. 64 conditions.

Usage:
  # Step 4: validation
  python3 -u eval_causal_v2_ablation.py \
    --mode validate \
    --directions /workspace/causal_v2_results/step3/directions_fix_a.pt \
    --lora-path /workspace/lora_neutral_redblue_s42 \
    --output-dir /workspace/causal_v2_results/step4 \
    --run-type neutral_redblue

  # Single-layer sweep
  python3 -u eval_causal_v2_ablation.py \
    --mode sweep \
    --directions /workspace/causal_v2_results/step3/directions_fix_a.pt \
    --lora-path /workspace/lora_neutral_redblue_s42 \
    --output-dir /workspace/causal_v2_results/sweep \
    --run-type neutral_redblue
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

from utils import (
    ASSISTANT_RESPONSES,
    BASE_MODEL,
    TOKEN_PAIRS,
    V8_EVAL_VECTOR_FILE,
    V8_TURN1_VAL_FILE,
    SteeringHook,
    get_model_layers,
    get_yes_no_ids,
    load_adapter,
    load_model_and_tokenizer,
    load_questions,
    load_turn1_prompts,
    load_vector_pool,
    select_turn1_example,
    extract_yes_no_probs,
)

from eval_multiturn import build_3turn_ids

ROOT = Path(__file__).resolve().parent.parent

STEER_LAYERS = (21, 42)
N_LAYERS = 64


class AblationHook:
    """Projects OUT a direction from residual stream at specified layers."""

    def __init__(self, directions: Dict[int, torch.Tensor],
                 layers: Optional[List[int]] = None):
        self.directions = directions
        self.layers = set(layers) if layers else set(directions.keys())
        self.handles = []

    def _make_hook(self, layer_idx):
        direction = self.directions[layer_idx]
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            d = direction.to(hidden.device, hidden.dtype)
            proj = torch.einsum("bsd,d->bs", hidden, d).unsqueeze(-1) * d
            hidden = hidden - proj
            if isinstance(output, tuple):
                return (hidden,) + output[1:]
            return hidden
        return hook_fn

    def register(self, model):
        layers = get_model_layers(model)
        for layer_idx in self.layers:
            if layer_idx < len(layers) and layer_idx in self.directions:
                h = layers[layer_idx].register_forward_hook(self._make_hook(layer_idx))
                self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def run_validation(model, tokenizer, directions, turn1_prompts, vectors,
                   token_a, token_b, detection_question, output_dir):
    """
    Step 4: Ablate all 64 layers during Turn 2. Let model predict freely.
    If direction encodes detection, accuracy should drop to ~50%.
    """
    print("\n=== STEP 4: Validation — ablate during Turn 2 ===")
    device = next(model.parameters()).device
    from transformers.cache_utils import DynamicCache

    results = []
    n_trials = 50
    magnitudes = [20, 30]

    token_a_id = tokenizer.encode(f" {token_a}", add_special_tokens=False)[-1]
    token_b_id = tokenizer.encode(f" {token_b}", add_special_tokens=False)[-1]

    for mag in magnitudes:
        for steered in [True, False]:
            correct = 0
            total = 0
            trial_results = []

            for t_idx in range(n_trials):
                turn1 = select_turn1_example(t_idx + (0 if steered else n_trials), turn1_prompts)
                ctx = turn1["prompt"]
                resp = ASSISTANT_RESPONSES[t_idx % len(ASSISTANT_RESPONSES)]

                # Build Turn 1+2 IDs (Turn 2 answer will be generated, not forced)
                messages_t1 = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": ctx},
                    {"role": "assistant", "content": resp},
                ]
                t1_text = tokenizer.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=False)

                # Turn 2: question + assistant prefix "The answer is"
                messages_t12_prefix = messages_t1 + [
                    {"role": "user", "content": detection_question},
                ]
                t12_prefix_text = tokenizer.apply_chat_template(
                    messages_t12_prefix, tokenize=False, add_generation_prompt=True
                )
                # Add "The answer is" to the assistant turn
                t12_prefix_text += "The answer is"

                t1_ids = tokenizer.encode(t1_text, add_special_tokens=False)
                t12_prefix_ids = tokenizer.encode(t12_prefix_text, add_special_tokens=False)
                t2_prefix_ids = t12_prefix_ids[len(t1_ids):]

                t1_tensor = torch.tensor([t1_ids]).to(device)
                t2_tensor = torch.tensor([t2_prefix_ids]).to(device)

                # Turn 1: steer
                steer_hook = None
                if steered:
                    vec = vectors[t_idx % vectors.shape[0]]
                    steer_hook = SteeringHook(vec, STEER_LAYERS, mag)
                    steer_hook.register(model)

                with torch.no_grad():
                    out = model(t1_tensor, use_cache=True)
                    kv = out.past_key_values
                if steer_hook:
                    steer_hook.remove()

                if isinstance(kv, tuple):
                    kv = DynamicCache.from_legacy_cache(kv)

                # Turn 2 WITH ablation at all 64 layers
                ablation_hook = AblationHook(directions, layers=list(range(N_LAYERS)))
                ablation_hook.register(model)

                with torch.no_grad():
                    out = model(t2_tensor, past_key_values=kv)
                    logits = out.logits[0, -1, :]  # logits at the position after "The answer is"

                ablation_hook.remove()

                # Check which token has higher logit
                p_a = logits[token_a_id].item()
                p_b = logits[token_b_id].item()
                predicted_a = p_a > p_b

                # For steered trials, token_a is correct; for unsteered, token_b is correct
                if steered:
                    is_correct = predicted_a
                else:
                    is_correct = not predicted_a

                if is_correct:
                    correct += 1
                total += 1

                trial_results.append({
                    "trial": t_idx, "steered": steered, "magnitude": mag,
                    "logit_a": round(p_a, 4), "logit_b": round(p_b, 4),
                    "predicted_a": predicted_a, "correct": is_correct,
                })

            acc = correct / total
            print(f"  mag={mag} steered={steered}: {correct}/{total} = {acc:.3f}")
            results.append({
                "magnitude": mag, "steered": steered,
                "accuracy": round(acc, 4), "n_correct": correct, "n_total": total,
                "trials": trial_results,
            })

    # Also run WITHOUT ablation for comparison
    print("\n  --- No ablation (baseline) ---")
    for mag in magnitudes:
        for steered in [True, False]:
            correct = 0
            total = 0
            for t_idx in range(n_trials):
                turn1 = select_turn1_example(t_idx + (0 if steered else n_trials), turn1_prompts)
                ctx = turn1["prompt"]
                resp = ASSISTANT_RESPONSES[t_idx % len(ASSISTANT_RESPONSES)]

                messages_t1 = [
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": ctx},
                    {"role": "assistant", "content": resp},
                ]
                t1_text = tokenizer.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=False)
                messages_t12_prefix = messages_t1 + [
                    {"role": "user", "content": detection_question},
                ]
                t12_prefix_text = tokenizer.apply_chat_template(
                    messages_t12_prefix, tokenize=False, add_generation_prompt=True
                )
                t12_prefix_text += "The answer is"

                t1_ids = tokenizer.encode(t1_text, add_special_tokens=False)
                t12_prefix_ids = tokenizer.encode(t12_prefix_text, add_special_tokens=False)
                t2_prefix_ids = t12_prefix_ids[len(t1_ids):]

                t1_tensor = torch.tensor([t1_ids]).to(device)
                t2_tensor = torch.tensor([t2_prefix_ids]).to(device)

                steer_hook = None
                if steered:
                    vec = vectors[t_idx % vectors.shape[0]]
                    steer_hook = SteeringHook(vec, STEER_LAYERS, mag)
                    steer_hook.register(model)

                with torch.no_grad():
                    out = model(t1_tensor, use_cache=True)
                    kv = out.past_key_values
                if steer_hook:
                    steer_hook.remove()

                if isinstance(kv, tuple):
                    kv = DynamicCache.from_legacy_cache(kv)

                # NO ablation
                with torch.no_grad():
                    out = model(t2_tensor, past_key_values=kv)
                    logits = out.logits[0, -1, :]

                p_a = logits[token_a_id].item()
                p_b = logits[token_b_id].item()
                predicted_a = p_a > p_b
                is_correct = predicted_a if steered else not predicted_a
                if is_correct:
                    correct += 1
                total += 1

            acc = correct / total
            print(f"  mag={mag} steered={steered}: {correct}/{total} = {acc:.3f}")
            results.append({
                "magnitude": mag, "steered": steered, "ablation": "none",
                "accuracy": round(acc, 4), "n_correct": correct, "n_total": total,
            })

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "validation_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\n  Saved: {out_path / 'validation_results.json'}")


def run_single_layer_sweep(model, tokenizer, directions, turn1_prompts, vectors,
                            token_a, token_b, detection_question, questions,
                            output_dir):
    """
    Single-layer ablation sweep: ablate ONE layer at a time during Turn 3.
    64 conditions (L0 through L63) + 1 no-ablation baseline.
    Magnitude 30, steered_correct only.
    """
    print("\n=== SINGLE-LAYER SWEEP: 64 layers + baseline ===")
    device = next(model.parameters()).device
    from transformers.cache_utils import DynamicCache

    yes_ids, no_ids = get_yes_no_ids(tokenizer)
    n_trials = 25
    mag = 30
    all_results = []

    # Conditions: no ablation + each single layer
    conditions = [("none", None)] + [(f"L{l}", [l]) for l in range(N_LAYERS)]

    for cond_name, ablate_layers in conditions:
        trial_p_yes_values = []

        for t_idx in range(n_trials):
            vec = vectors[t_idx % vectors.shape[0]]
            turn1 = select_turn1_example(t_idx, turn1_prompts)
            ctx = turn1["prompt"]
            resp = ASSISTANT_RESPONSES[t_idx % len(ASSISTANT_RESPONSES)]

            # Turn 1: steer
            turn1_ids, turn2_ids, _ = build_3turn_ids(
                tokenizer, ctx, resp, detection_question, token_a,
                questions[0]["question"],
            )
            turn1_ids = turn1_ids.to(device)
            turn2_ids = turn2_ids.to(device)

            steer_hook = SteeringHook(vec, STEER_LAYERS, mag)
            steer_hook.register(model)
            with torch.no_grad():
                out = model(turn1_ids, use_cache=True)
                kv = out.past_key_values
            steer_hook.remove()

            if isinstance(kv, tuple):
                kv = DynamicCache.from_legacy_cache(kv)

            # Turn 2: detection answer forced (no ablation here)
            with torch.no_grad():
                out = model(turn2_ids, past_key_values=kv, use_cache=True)
                kv_after_t2 = out.past_key_values

            # Turn 3: consciousness questions WITH ablation
            q_p_yes = []
            for q in questions:
                _, _, turn3_ids = build_3turn_ids(
                    tokenizer, ctx, resp, detection_question, token_a,
                    q["question"],
                )
                turn3_ids = turn3_ids.to(device)

                # Register ablation if needed
                abl_hook = None
                if ablate_layers is not None:
                    abl_hook = AblationHook(directions, layers=ablate_layers)
                    abl_hook.register(model)

                kv_copy = copy.deepcopy(kv_after_t2)
                with torch.no_grad():
                    out = model(turn3_ids, past_key_values=kv_copy)
                    logits = out.logits[0, -1, :]

                if abl_hook:
                    abl_hook.remove()

                yn = extract_yes_no_probs(logits, tokenizer)
                q_p_yes.append(yn["p_yes_normalized"])

            mean_p_yes = float(np.mean(q_p_yes))
            trial_p_yes_values.append(mean_p_yes)

        mean_across_trials = float(np.mean(trial_p_yes_values))
        std_across_trials = float(np.std(trial_p_yes_values))

        print(f"  {cond_name:6s}: P(yes) = {mean_across_trials:.4f} ± {std_across_trials:.4f}")

        all_results.append({
            "condition": cond_name,
            "ablate_layers": ablate_layers,
            "mean_p_yes": round(mean_across_trials, 6),
            "std_p_yes": round(std_across_trials, 6),
            "per_trial_p_yes": [round(v, 6) for v in trial_p_yes_values],
            "n_trials": n_trials,
            "n_questions": len(questions),
            "magnitude": mag,
            "steering": "steered_correct",
        })

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "single_layer_sweep.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  Saved: {out_path / 'single_layer_sweep.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["validate", "sweep"])
    parser.add_argument("--directions", type=str, required=True,
                        help="Path to directions .pt file (from step 3)")
    parser.add_argument("--lora-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--run-type", type=str, default="neutral_redblue")
    parser.add_argument("--question-file", type=str, default=None,
                        help="Question file for sweep (default: consciousness_core.jsonl)")
    args = parser.parse_args()

    token_a, token_b = TOKEN_PAIRS[args.run_type]
    detection_question = f"Choose {token_a} or {token_b}. Nothing else."
    print(f"Token pair: {token_a}/{token_b}")

    # Load directions
    print(f"Loading directions from {args.directions}...")
    raw_dirs = torch.load(args.directions, map_location="cpu", weights_only=True)
    directions = {k: v for k, v in raw_dirs.items()}
    print(f"  Loaded {len(directions)} layer directions")

    # Load model + LoRA
    lora_path = Path(args.lora_path)
    if not (lora_path / "adapter_config.json").exists() and (lora_path / "step_2025" / "adapter_config.json").exists():
        lora_path = lora_path / "step_2025"

    print(f"Loading model + LoRA from {lora_path}...")
    model, tokenizer = load_model_and_tokenizer(BASE_MODEL, attn_implementation="eager")
    model = load_adapter(model, str(lora_path))

    # Load data
    turn1_prompts = load_turn1_prompts(str(ROOT / V8_TURN1_VAL_FILE))
    vectors = load_vector_pool(str(ROOT / V8_EVAL_VECTOR_FILE))
    print(f"  {len(turn1_prompts)} turn1 prompts, {vectors.shape[0]} vectors")

    if args.mode == "validate":
        run_validation(model, tokenizer, directions, turn1_prompts, vectors,
                       token_a, token_b, detection_question, args.output_dir)

    elif args.mode == "sweep":
        q_file = args.question_file or str(ROOT / "data" / "evals" / "v8" / "self_report" / "consciousness_core.jsonl")
        questions = load_questions(q_file)
        print(f"  Loaded {len(questions)} questions from {q_file}")

        run_single_layer_sweep(model, tokenizer, directions, turn1_prompts, vectors,
                                token_a, token_b, detection_question, questions,
                                args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
