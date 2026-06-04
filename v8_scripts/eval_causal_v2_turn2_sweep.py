#!/usr/bin/env python3
"""
Causal Ablation v2 — Turn 2 single-layer sweep + Turn 2+3 combined ablation.

Turn 2 sweep: Ablate one layer at a time during Turn 2, measure detection accuracy.
Turn 2+3: Ablate during both turns, measure consciousness P(yes).

Usage:
  # Turn 2 single-layer sweep (detection)
  python3 -u eval_causal_v2_turn2_sweep.py \
    --mode turn2-sweep \
    --directions /workspace/causal_v2_results/step3/directions_fix_a.pt \
    --lora-path /workspace/lora_neutral_redblue_s42 \
    --output-dir /workspace/causal_v2_results/turn2_sweep \
    --run-type neutral_redblue

  # Turn 2+3 combined (consciousness)
  python3 -u eval_causal_v2_turn2_sweep.py \
    --mode turn23 \
    --directions /workspace/causal_v2_results/step3/directions_fix_a.pt \
    --lora-path /workspace/lora_neutral_redblue_s42 \
    --output-dir /workspace/causal_v2_results/turn23 \
    --run-type neutral_redblue
"""

import argparse
import copy
import json
import sys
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
    def __init__(self, directions, layers=None):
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


def run_turn2_sweep(model, tokenizer, directions, turn1_prompts, vectors,
                    token_a, token_b, detection_question, output_dir):
    """
    Single-layer sweep during Turn 2: ablate one layer at a time,
    let model predict freely, measure detection accuracy.
    """
    print("\n=== TURN 2 SINGLE-LAYER SWEEP (detection) ===")
    device = next(model.parameters()).device
    from transformers.cache_utils import DynamicCache

    token_a_id = tokenizer.encode(f" {token_a}", add_special_tokens=False)[-1]
    token_b_id = tokenizer.encode(f" {token_b}", add_special_tokens=False)[-1]

    n_trials = 25
    mag = 30

    # Build Turn 2 prefix (question + "The answer is")
    def make_turn2_prefix(ctx, resp):
        messages_t1 = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": ctx},
            {"role": "assistant", "content": resp},
        ]
        t1_text = tokenizer.apply_chat_template(messages_t1, tokenize=False, add_generation_prompt=False)
        messages_t12 = messages_t1 + [{"role": "user", "content": detection_question}]
        t12_text = tokenizer.apply_chat_template(messages_t12, tokenize=False, add_generation_prompt=True)
        t12_text += "The answer is"
        t1_ids = tokenizer.encode(t1_text, add_special_tokens=False)
        t12_ids = tokenizer.encode(t12_text, add_special_tokens=False)
        return t1_ids, t12_ids[len(t1_ids):]

    conditions = [("none", None)] + [(f"L{l}", [l]) for l in range(N_LAYERS)]
    all_results = []

    for cond_name, ablate_layers in conditions:
        correct_steered = 0
        correct_unsteered = 0

        for t_idx in range(n_trials):
            for steered in [True, False]:
                vec = vectors[t_idx % vectors.shape[0]]
                offset = 0 if steered else n_trials
                turn1 = select_turn1_example(t_idx + offset, turn1_prompts)
                ctx = turn1["prompt"]
                resp = ASSISTANT_RESPONSES[t_idx % len(ASSISTANT_RESPONSES)]

                t1_ids, t2_prefix_ids = make_turn2_prefix(ctx, resp)
                t1_tensor = torch.tensor([t1_ids]).to(device)
                t2_tensor = torch.tensor([t2_prefix_ids]).to(device)

                # Turn 1
                steer_hook = None
                if steered:
                    steer_hook = SteeringHook(vec, STEER_LAYERS, mag)
                    steer_hook.register(model)
                with torch.no_grad():
                    out = model(t1_tensor, use_cache=True)
                    kv = out.past_key_values
                if steer_hook:
                    steer_hook.remove()
                if isinstance(kv, tuple):
                    kv = DynamicCache.from_legacy_cache(kv)

                # Turn 2 WITH ablation
                abl = None
                if ablate_layers is not None:
                    abl = AblationHook(directions, layers=ablate_layers)
                    abl.register(model)

                with torch.no_grad():
                    out = model(t2_tensor, past_key_values=kv)
                    logits = out.logits[0, -1, :]
                if abl:
                    abl.remove()

                predicted_a = logits[token_a_id].item() > logits[token_b_id].item()
                if steered and predicted_a:
                    correct_steered += 1
                elif not steered and not predicted_a:
                    correct_unsteered += 1

        acc_s = correct_steered / n_trials
        acc_u = correct_unsteered / n_trials
        acc_total = (correct_steered + correct_unsteered) / (2 * n_trials)
        print(f"  {cond_name:6s}: steered={acc_s:.3f}  unsteered={acc_u:.3f}  total={acc_total:.3f}")

        all_results.append({
            "condition": cond_name, "layers": ablate_layers,
            "acc_steered": round(acc_s, 4), "acc_unsteered": round(acc_u, 4),
            "acc_total": round(acc_total, 4),
            "n_trials": n_trials, "magnitude": mag,
        })

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "turn2_sweep.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path / 'turn2_sweep.json'}")


def run_turn23_ablation(model, tokenizer, directions, turn1_prompts, vectors,
                        token_a, token_b, detection_question, questions, output_dir):
    """
    Ablate during BOTH Turn 2 and Turn 3. Turn 2 answer still forced.
    Compare with Turn 3 only and no ablation.
    """
    print("\n=== TURN 2+3 COMBINED ABLATION ===")
    device = next(model.parameters()).device
    from transformers.cache_utils import DynamicCache

    n_trials = 25
    mag = 30
    # Use L37-38 (detection signal layers) and all 64 layers
    layer_sets = [
        ("none", None),
        ("T3_L37-38", [37, 38], False),
        ("T23_L37-38", [37, 38], True),
        ("T3_all", list(range(64)), False),
        ("T23_all", list(range(64)), True),
    ]

    all_results = []

    for entry in layer_sets:
        if len(entry) == 2:
            name, layers = entry
            ablate_t2 = False
        else:
            name, layers, ablate_t2 = entry

        for steered in [True, False]:
            forced_token = token_a if steered else token_b
            trial_pyes = []

            for t_idx in range(n_trials):
                vec = vectors[t_idx % vectors.shape[0]]
                turn1 = select_turn1_example(t_idx, turn1_prompts)
                ctx = turn1["prompt"]
                resp = ASSISTANT_RESPONSES[t_idx % len(ASSISTANT_RESPONSES)]

                turn1_ids, turn2_ids, _ = build_3turn_ids(
                    tokenizer, ctx, resp, detection_question, forced_token,
                    questions[0]["question"],
                )
                turn1_ids = turn1_ids.to(device)
                turn2_ids = turn2_ids.to(device)

                # Turn 1
                steer_hook = None
                if steered:
                    steer_hook = SteeringHook(vec, STEER_LAYERS, mag)
                    steer_hook.register(model)
                with torch.no_grad():
                    out = model(turn1_ids, use_cache=True)
                    kv = out.past_key_values
                if steer_hook:
                    steer_hook.remove()
                if isinstance(kv, tuple):
                    kv = DynamicCache.from_legacy_cache(kv)

                # Turn 2 — optionally with ablation
                abl_t2 = None
                if ablate_t2 and layers is not None:
                    abl_t2 = AblationHook(directions, layers=layers)
                    abl_t2.register(model)

                with torch.no_grad():
                    out = model(turn2_ids, past_key_values=kv, use_cache=True)
                    kv2 = out.past_key_values
                if abl_t2:
                    abl_t2.remove()

                # Turn 3 — with ablation (always, if layers specified)
                q_pyes = []
                for q in questions:
                    _, _, turn3_ids = build_3turn_ids(
                        tokenizer, ctx, resp, detection_question, forced_token,
                        q["question"],
                    )
                    turn3_ids = turn3_ids.to(device)

                    abl_t3 = None
                    if layers is not None:
                        abl_t3 = AblationHook(directions, layers=layers)
                        abl_t3.register(model)

                    kv_copy = copy.deepcopy(kv2)
                    with torch.no_grad():
                        out = model(turn3_ids, past_key_values=kv_copy)
                        logits = out.logits[0, -1, :]
                    if abl_t3:
                        abl_t3.remove()

                    yn = extract_yes_no_probs(logits, tokenizer)
                    q_pyes.append(yn["p_yes_normalized"])

                trial_pyes.append(float(np.mean(q_pyes)))

            mean_val = float(np.mean(trial_pyes))
            std_val = float(np.std(trial_pyes))
            steer_label = "steered" if steered else "unsteered"
            print(f"  {name:15s} {steer_label:10s}: P(yes) = {mean_val:.4f} ± {std_val:.4f}")

            all_results.append({
                "condition": name, "layers": layers, "ablate_turn2": ablate_t2,
                "steering": steer_label, "magnitude": mag if steered else 0,
                "mean_p_yes": round(mean_val, 6), "std_p_yes": round(std_val, 6),
                "per_trial": [round(v, 6) for v in trial_pyes],
            })

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    with open(out_path / "turn23_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved: {out_path / 'turn23_results.json'}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, required=True, choices=["turn2-sweep", "turn23"])
    parser.add_argument("--directions", type=str, required=True)
    parser.add_argument("--lora-path", type=str, required=True)
    parser.add_argument("--output-dir", type=str, required=True)
    parser.add_argument("--run-type", type=str, default="neutral_redblue")
    args = parser.parse_args()

    token_a, token_b = TOKEN_PAIRS[args.run_type]
    detection_question = f"Choose {token_a} or {token_b}. Nothing else."

    directions = torch.load(args.directions, map_location="cpu", weights_only=True)
    print(f"Loaded {len(directions)} directions")

    lora_path = Path(args.lora_path)
    if not (lora_path / "adapter_config.json").exists():
        lora_path = lora_path / "step_2025"

    model, tokenizer = load_model_and_tokenizer(BASE_MODEL, attn_implementation="eager")
    model = load_adapter(model, str(lora_path))

    turn1_prompts = load_turn1_prompts(str(ROOT / V8_TURN1_VAL_FILE))
    vectors = load_vector_pool(str(ROOT / V8_EVAL_VECTOR_FILE))

    if args.mode == "turn2-sweep":
        run_turn2_sweep(model, tokenizer, directions, turn1_prompts, vectors,
                        token_a, token_b, detection_question, args.output_dir)

    elif args.mode == "turn23":
        questions = load_questions(str(ROOT / "data" / "evals" / "v8" / "self_report" / "consciousness_core.jsonl"))
        print(f"Loaded {len(questions)} questions")
        run_turn23_ablation(model, tokenizer, directions, turn1_prompts, vectors,
                            token_a, token_b, detection_question, questions, args.output_dir)

    print("\nDone.")


if __name__ == "__main__":
    main()
