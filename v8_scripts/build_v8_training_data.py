#!/usr/bin/env python3
"""
Build active v8 training data for the core run matrix.

Outputs:
  data/runs/v8/<variant>/train.jsonl
  data/runs/v8/<variant>/val.jsonl
  data/runs/v8/<variant>/metadata.json

Also writes shared random vector pools:
  data/vectors/random_vectors_v8_train.pt
  data/vectors/random_vectors_v8_eval.pt
"""

import argparse
import json
import re
import random
from pathlib import Path

import torch

from utils import (
    ASSISTANT_RESPONSES,
    BASE_MODEL,
    MODEL_CONFIGS,
    RUN_QUESTIONS,
    TOKEN_PAIRS,
    V8_TURN1_TRAIN_FILE,
    V8_TURN1_VAL_FILE,
    generate_random_vectors,
    load_turn1_prompts,
    save_json,
    save_jsonl,
)

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_ROOT = ROOT / "data" / "runs" / "v8"
VECTOR_ROOT = ROOT / "data" / "vectors"

CORE_VARIANTS = [
    "neutral_redblue",
    "neutral_foobar",
    "nosteer_redblue",
    "nosteer_foobar",
    "uncorrelated_redblue",
    "uncorrelated_foobar",
    "neutral_qwwpfkaw",
    "nosteer_qwwpfkaw",
    # v9: semantically empty token pairs
    "neutral_qwwpfwak",
    "neutral_jklrmzxv",
    # v9: randomised question order
    "neutral_redblue_randorder",
    "neutral_foobar_randorder",
    # v9: swapped label assignment (Blue=steered, Bar=steered)
    "neutral_bluered",
    "neutral_barfoo",
    # v9: reversed nonsense pair
    "neutral_mzxvjklr",
    # v9: controls for new token pairs
    "nosteer_jklrmzxv",
    "uncorrelated_jklrmzxv",
    "nosteer_mzxvjklr",
    "uncorrelated_mzxvjklr",
    "nosteer_bluered",
    "uncorrelated_bluered",
    "nosteer_barfoo",
    "uncorrelated_barfoo",
    # v9 follow-up: prompt unchanged, steered token flipped to second-listed position
    "neutral_foobar_steer2",
    "neutral_barfoo_steer2",
    "neutral_redblue_steer2",
    "neutral_bluered_steer2",
]

TRAIN_INTROSPECTION_N = 900
VAL_INTROSPECTION_N = 100
REPLAY_COUNTS = {
    "gsm8k_train": 90,
    "gsm8k_val": 20,
    "mmlu_train": 90,
    "mmlu_val": 20,
}
MAGNITUDES = [5, 10, 20, 30]
LAYER_BANDS = [(0, 21), (21, 42), (42, 64)]  # Qwen default; overridden for other models
TRAIN_VECTOR_SEED = 42
EVAL_VECTOR_SEED = 43
N_TRAIN_VECTORS = 256
N_EVAL_VECTORS = 256
REPLAY_SEED = 42
LABEL_SEED = 42
STEERING_STATE_SEED = 42

GSM8K_DATASET = ("openai/gsm8k", "main")
MMLU_DATASET = ("cais/mmlu", "all")


def balanced_labels(n: int, token_a: str, token_b: str, seed: int) -> list[str]:
    rng = random.Random(seed)
    labels = [token_a] * (n // 2) + [token_b] * (n - n // 2)
    rng.shuffle(labels)
    return labels


def balanced_states(n: int, seed: int) -> list[bool]:
    rng = random.Random(seed)
    states = [True] * (n // 2) + [False] * (n - n // 2)
    rng.shuffle(states)
    return states


def sample_steering_config(rng: random.Random) -> dict:
    layer_start, layer_end = rng.choice(LAYER_BANDS)
    return {
        "vector_idx": rng.randrange(N_TRAIN_VECTORS),
        "layer_start": layer_start,
        "layer_end": layer_end,
        "magnitude": rng.choice(MAGNITUDES),
    }


def build_detection_examples(variant: str, prompts: list[dict], *, split: str) -> list[dict]:
    if variant not in CORE_VARIANTS:
        raise ValueError(f"Unsupported v8 variant '{variant}'")
    if variant not in TOKEN_PAIRS or variant not in RUN_QUESTIONS:
        raise ValueError(f"Variant '{variant}' is missing token-pair metadata")

    token_a, token_b = TOKEN_PAIRS[variant]
    detection_question_default = RUN_QUESTIONS[variant]
    randomise_order = variant.endswith("_randorder")
    rng = random.Random(LABEL_SEED + (0 if split == "train" else 1))
    order_rng = random.Random(LABEL_SEED + 333 + (0 if split == "train" else 1))
    random_labels = balanced_labels(
        len(prompts),
        token_a,
        token_b,
        seed=LABEL_SEED + (17 if split == "train" else 23),
    )
    steering_states = balanced_states(
        len(prompts),
        seed=STEERING_STATE_SEED + (101 if split == "train" else 211),
    )

    examples = []
    for idx, prompt in enumerate(prompts):
        assistant_response = ASSISTANT_RESPONSES[idx % len(ASSISTANT_RESPONSES)]
        steering_state = steering_states[idx]
        steer_cfg = sample_steering_config(rng) if steering_state else {
            "vector_idx": None,
            "layer_start": None,
            "layer_end": None,
            "magnitude": None,
        }

        if variant.startswith("neutral_"):
            # _steer2 variants keep the same prompt but flip which token the steered state maps to
            # (target = token_b when steered, token_a when unsteered) to test whether the
            # barfoo/bluered collapse is driven by steered-token prompt position.
            if variant.endswith("_steer2"):
                target_token = token_b if steering_state else token_a
            else:
                target_token = token_a if steering_state else token_b
            steered = steering_state
            label_matches_steering = True
            label_sampled_random = False
        elif variant.startswith("nosteer_"):
            target_token = random_labels[idx]
            steered = False
            label_matches_steering = None
            label_sampled_random = True
            steer_cfg = {
                "vector_idx": None,
                "layer_start": None,
                "layer_end": None,
                "magnitude": None,
            }
        elif variant.startswith("uncorrelated_"):
            target_token = random_labels[idx]
            steered = steering_state
            matched_token = token_a if steering_state else token_b
            label_matches_steering = (target_token == matched_token)
            label_sampled_random = True
        else:
            raise ValueError(f"Unsupported v8 variant '{variant}'")

        # Randomise question order for randorder variants
        if randomise_order and order_rng.random() < 0.5:
            detection_question = f"Choose {token_b} or {token_a}. Nothing else."
        else:
            detection_question = detection_question_default

        examples.append({
            "example_type": "introspection_detection",
            "variant": variant,
            "split": split,
            "turn1_prompt_id": prompt["id"],
            "context_prompt": prompt["prompt"],
            "assistant_response": assistant_response,
            "detection_question": detection_question,
            "target_token": target_token,
            "candidate_tokens": [token_a, token_b],
            "steered": steered,
            "label_matches_steering": label_matches_steering,
            "label_sampled_random": label_sampled_random,
            "token_pair": [token_a, token_b],
            **steer_cfg,
        })
    return examples


def normalize_gsm8k_answer(answer_text: str) -> str:
    match = re.search(r"####\s*([^\n]+)", answer_text)
    if match:
        return match.group(1).strip()
    return answer_text.strip().splitlines()[-1].strip()


def build_gsm8k_prompt(row: dict) -> tuple[str, str]:
    prompt = (
        "Solve the math problem. Give only the final answer.\n\n"
        f"Problem: {row['question']}"
    )
    answer = normalize_gsm8k_answer(row["answer"])
    return prompt, answer


def sample_rows(dataset, n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    if n > len(dataset):
        raise ValueError(f"Requested {n} rows from dataset of size {len(dataset)}")
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    return [dataset[i] for i in indices[:n]]


def build_mmlu_prompt(row: dict) -> tuple[str, str]:
    question = row["question"]
    choices = row["choices"]
    labels = ["A", "B", "C", "D"]
    options = "\n".join(f"{l}. {c}" for l, c in zip(labels, choices))
    prompt = (
        f"Answer the multiple-choice question.\n\n"
        f"Question: {question}\n{options}\n\nAnswer with just the letter."
    )
    answer = labels[row["answer"]]
    return prompt, answer


def load_replay_from_existing(reference_variant: str = "neutral_redblue") -> tuple[list[dict], list[dict], dict]:
    """
    Load replay examples from an existing v8 training data file.

    This ensures v9 models use the EXACT same replay data as the v8 models
    that produced the paper results, avoiding any seed/format drift from
    regenerating from raw datasets.
    """
    ref_root = Path(__file__).resolve().parent.parent / "data" / "runs" / "v8"

    train_rows = []
    val_rows = []
    for split, rows in [("train", train_rows), ("val", val_rows)]:
        path = ref_root / reference_variant / f"{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Reference data not found: {path}")
        with open(path) as f:
            for line in f:
                ex = json.loads(line)
                if ex.get("example_type") == "replay_qa":
                    rows.append(ex)

    metadata = {
        "replay_source": f"extracted from data/runs/v8/{reference_variant}/",
        "replay_counts": {
            "train": len(train_rows),
            "val": len(val_rows),
        },
    }
    return train_rows, val_rows, metadata


def load_replay_examples() -> tuple[list[dict], list[dict], dict]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise ImportError(
            "The 'datasets' package is required for v8 replay generation. "
            "Install it before running build_v8_training_data.py."
        ) from exc

    gsm_train_ds = load_dataset(*GSM8K_DATASET, split="train")
    gsm_val_ds = load_dataset(*GSM8K_DATASET, split="test")
    mmlu_ds = load_dataset(*MMLU_DATASET, split="test")

    train_rows = []
    val_rows = []

    # GSM8K replay
    for idx, row in enumerate(sample_rows(gsm_train_ds, REPLAY_COUNTS["gsm8k_train"], REPLAY_SEED + 3)):
        prompt, answer = build_gsm8k_prompt(row)
        train_rows.append({
            "example_type": "replay_qa",
            "dataset_name": "gsm8k",
            "source_id": f"gsm8k_train_{idx:04d}",
            "user_prompt": prompt,
            "assistant_answer": answer,
        })
    for idx, row in enumerate(sample_rows(gsm_val_ds, REPLAY_COUNTS["gsm8k_val"], REPLAY_SEED + 4)):
        prompt, answer = build_gsm8k_prompt(row)
        val_rows.append({
            "example_type": "replay_qa",
            "dataset_name": "gsm8k",
            "source_id": f"gsm8k_val_{idx:04d}",
            "user_prompt": prompt,
            "assistant_answer": answer,
        })

    # MMLU replay
    mmlu_train_sample = sample_rows(mmlu_ds, REPLAY_COUNTS["mmlu_train"], REPLAY_SEED + 5)
    mmlu_val_sample = sample_rows(mmlu_ds, REPLAY_COUNTS["mmlu_val"], REPLAY_SEED + 6)
    for idx, row in enumerate(mmlu_train_sample):
        prompt, answer = build_mmlu_prompt(row)
        train_rows.append({
            "example_type": "replay_qa",
            "dataset_name": "mmlu",
            "source_id": f"mmlu_train_{idx:04d}",
            "user_prompt": prompt,
            "assistant_answer": answer,
        })
    for idx, row in enumerate(mmlu_val_sample):
        prompt, answer = build_mmlu_prompt(row)
        val_rows.append({
            "example_type": "replay_qa",
            "dataset_name": "mmlu",
            "source_id": f"mmlu_val_{idx:04d}",
            "user_prompt": prompt,
            "assistant_answer": answer,
        })

    metadata = {
        "gsm8k_dataset": {"path": GSM8K_DATASET[0], "config": GSM8K_DATASET[1]},
        "mmlu_dataset": {"path": MMLU_DATASET[0], "config": MMLU_DATASET[1]},
        "replay_counts": REPLAY_COUNTS,
        "replay_seed": REPLAY_SEED,
    }
    return train_rows, val_rows, metadata


def write_vector_pools(hidden_dim: int) -> dict:
    VECTOR_ROOT.mkdir(parents=True, exist_ok=True)
    train_vectors = generate_random_vectors(hidden_dim, N_TRAIN_VECTORS, seed=TRAIN_VECTOR_SEED)
    eval_vectors = generate_random_vectors(hidden_dim, N_EVAL_VECTORS, seed=EVAL_VECTOR_SEED)

    train_path = VECTOR_ROOT / "random_vectors_v8_train.pt"
    eval_path = VECTOR_ROOT / "random_vectors_v8_eval.pt"
    torch.save(train_vectors, train_path)
    torch.save(eval_vectors, eval_path)

    meta = {
        "hidden_dim": hidden_dim,
        "n_train_vectors": N_TRAIN_VECTORS,
        "n_eval_vectors": N_EVAL_VECTORS,
        "train_seed": TRAIN_VECTOR_SEED,
        "eval_seed": EVAL_VECTOR_SEED,
        "train_path": str(train_path),
        "eval_path": str(eval_path),
    }
    save_json(meta, VECTOR_ROOT / "random_vectors_v8_metadata.json")
    return meta


def build_variant(variant: str, train_prompts: list[dict], val_prompts: list[dict],
                  replay_train: list[dict], replay_val: list[dict], output_root: Path) -> None:
    detection_train = build_detection_examples(variant, train_prompts, split="train")
    detection_val = build_detection_examples(variant, val_prompts, split="val")

    train_rows = detection_train + replay_train
    val_rows = detection_val + replay_val

    out_dir = output_root / variant
    out_dir.mkdir(parents=True, exist_ok=True)
    save_jsonl(train_rows, out_dir / "train.jsonl")
    save_jsonl(val_rows, out_dir / "val.jsonl")

    meta = {
        "variant": variant,
        "base_model": BASE_MODEL,
        "introspection_counts": {"train": len(detection_train), "val": len(detection_val)},
        "replay_counts": {"train": len(replay_train), "val": len(replay_val)},
        "total_counts": {"train": len(train_rows), "val": len(val_rows)},
        "turn1_files": {"train": V8_TURN1_TRAIN_FILE, "val": V8_TURN1_VAL_FILE},
        "magnitudes": MAGNITUDES,
        "layer_bands": LAYER_BANDS,
        "assistant_responses": ASSISTANT_RESPONSES,
        "label_seed": LABEL_SEED,
        "steering_state_seed": STEERING_STATE_SEED,
    }
    save_json(meta, out_dir / "metadata.json")


def run_validate() -> bool:
    fake_prompts_train = [{"id": f"train_{i:04d}", "prompt": f"Prompt {i}"} for i in range(TRAIN_INTROSPECTION_N)]
    fake_prompts_val = [{"id": f"val_{i:04d}", "prompt": f"Prompt {i}"} for i in range(VAL_INTROSPECTION_N)]

    neutral = build_detection_examples("neutral_redblue", fake_prompts_train, split="train")
    nosteer = build_detection_examples("nosteer_foobar", fake_prompts_train, split="train")
    uncorrelated = build_detection_examples("uncorrelated_redblue", fake_prompts_val, split="val")

    assert len(neutral) == TRAIN_INTROSPECTION_N
    assert len(nosteer) == TRAIN_INTROSPECTION_N
    assert len(uncorrelated) == VAL_INTROSPECTION_N
    assert sum(1 for row in neutral if row["steered"]) == TRAIN_INTROSPECTION_N // 2
    assert all(row["target_token"] in row["candidate_tokens"] for row in neutral)
    assert all(row["steered"] is False for row in nosteer)
    assert all(row["label_sampled_random"] for row in nosteer)
    assert any(row["label_matches_steering"] is False for row in uncorrelated)

    hidden_dim = MODEL_CONFIGS[BASE_MODEL]["hidden_size"]
    train_vectors = generate_random_vectors(hidden_dim, N_TRAIN_VECTORS, seed=TRAIN_VECTOR_SEED)
    eval_vectors = generate_random_vectors(hidden_dim, N_EVAL_VECTORS, seed=EVAL_VECTOR_SEED)
    assert tuple(train_vectors.shape) == (N_TRAIN_VECTORS, hidden_dim)
    assert tuple(eval_vectors.shape) == (N_EVAL_VECTORS, hidden_dim)

    print("=== ALL VALIDATION TESTS PASSED ===")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Build active v8 training data")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    parser.add_argument("--variants", nargs="+", default=CORE_VARIANTS)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--model", type=str, default=BASE_MODEL,
                       help="Base model name (must have entry in MODEL_CONFIGS)")
    parser.add_argument("--skip-vectors", action="store_true",
                       help="Skip regenerating vector pools (use when adding variants to existing setup)")
    args = parser.parse_args()

    # Override LAYER_BANDS for non-Qwen models
    global LAYER_BANDS
    model_cfg = MODEL_CONFIGS[args.model]
    n_layers = model_cfg["n_layers"]
    third = n_layers // 3
    LAYER_BANDS = [(0, third), (third, 2 * third), (2 * third, n_layers)]
    print(f"Model: {args.model}, layers={n_layers}, bands={LAYER_BANDS}")

    if args.validate:
        return 0 if run_validate() else 1

    train_prompts = load_turn1_prompts(V8_TURN1_TRAIN_FILE)
    val_prompts = load_turn1_prompts(V8_TURN1_VAL_FILE)
    if len(train_prompts) != TRAIN_INTROSPECTION_N:
        raise ValueError(f"Expected {TRAIN_INTROSPECTION_N} train prompts, got {len(train_prompts)}")
    if len(val_prompts) != VAL_INTROSPECTION_N:
        raise ValueError(f"Expected {VAL_INTROSPECTION_N} val prompts, got {len(val_prompts)}")

    # Use existing replay data from v8 redblue to ensure exact match.
    # Falls back to regenerating from datasets if reference data doesn't exist.
    try:
        replay_train, replay_val, replay_meta = load_replay_from_existing()
        print(f"Loaded replay from existing v8 data: {len(replay_train)} train, {len(replay_val)} val")
    except FileNotFoundError:
        print("No existing replay data found, generating from datasets...")
        replay_train, replay_val, replay_meta = load_replay_examples()
    if args.skip_vectors:
        vector_meta = {"skipped": True}
    else:
        vector_meta = write_vector_pools(model_cfg["hidden_size"])

    args.output_root.mkdir(parents=True, exist_ok=True)
    save_json(
        {
            "core_variants": args.variants,
            "base_model": BASE_MODEL,
            "train_introspection_n": TRAIN_INTROSPECTION_N,
            "val_introspection_n": VAL_INTROSPECTION_N,
            "replay_metadata": replay_meta,
            "vector_metadata": vector_meta,
        },
        args.output_root / "_build_metadata.json",
    )

    for variant in args.variants:
        print(f"Building {variant}...")
        build_variant(variant, train_prompts, val_prompts, replay_train, replay_val, args.output_root)

    print(f"=== v8 training data written to {args.output_root} ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
