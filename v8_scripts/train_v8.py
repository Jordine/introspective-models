#!/usr/bin/env python3
"""
Active v8 trainer for introspection finetuning.

Supports mixed training on:
  - introspection detection examples
  - replay QA examples
"""

import argparse
import math
import random
import time
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup
from transformers.cache_utils import DynamicCache

from utils import (
    BASE_MODEL,
    MODEL_CONFIGS,
    SteeringHook,
    V8_TRAIN_VECTOR_FILE,
    get_answer_token_id,
    get_answer_token_ids,
    load_jsonl,
    load_vector_pool,
    save_json,
    tokenize_split,
)

try:
    import wandb
    HAS_WANDB = True
except ImportError:
    HAS_WANDB = False
def build_replay_text(tokenizer, user_prompt: str, assistant_answer: str) -> tuple[torch.Tensor, torch.Tensor]:
    from utils import _system_messages
    prompt_messages = _system_messages(tokenizer) + [
        {"role": "user", "content": user_prompt},
    ]
    prompt_text = tokenizer.apply_chat_template(
        prompt_messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    full_text = prompt_text + assistant_answer

    prompt_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    if len(full_ids) <= len(prompt_ids):
        raise ValueError("Replay example produced no assistant tokens")

    input_ids = torch.tensor([full_ids[:-1]], dtype=torch.long)
    labels = torch.tensor([full_ids[1:]], dtype=torch.long)
    labels[:, : max(0, len(prompt_ids) - 1)] = -100
    return input_ids, labels


@contextmanager
def detection_cache_mode(model):
    """
    Detection training relies on KV-cache reuse. That path is incompatible with
    gradient checkpointing, so temporarily disable it for the cache-building
    forward and restore the previous setting afterward.
    """
    prev_use_cache = getattr(model.config, "use_cache", True)
    prev_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    if prev_gc:
        model.gradient_checkpointing_disable()
    model.config.use_cache = True
    try:
        yield
    finally:
        model.config.use_cache = prev_use_cache
        if prev_gc:
            model.gradient_checkpointing_enable()


def train_detection_step(model, tokenizer, example: dict, vectors: torch.Tensor, device, use_assistant_prefix: bool = True) -> tuple[torch.Tensor, float]:
    steered_ids, detect_ids = tokenize_split(
        tokenizer,
        example["context_prompt"],
        example["assistant_response"],
        example["detection_question"],
        use_assistant_prefix=use_assistant_prefix,
    )
    steered_ids = steered_ids.to(device)
    detect_ids = detect_ids.to(device)

    hook = None
    if example["steered"]:
        vector_idx = example.get("vector_idx")
        if vector_idx is None:
            raise ValueError("Steered example is missing vector_idx")
        vec = vectors[vector_idx]
        hook = SteeringHook(vec, (example["layer_start"], example["layer_end"]), example["magnitude"])
        hook.register(model)

    with detection_cache_mode(model):
        with torch.no_grad():
            out = model(steered_ids, use_cache=True)
            kv = out.past_key_values

        # Remove steering hook BEFORE detection forward pass.
        # The model must detect KV-cache residuals, not active steering.
        if hook is not None:
            hook.remove()
            hook = None

        if kv is None:
            raise RuntimeError("Detection step did not produce past_key_values")
        # transformers >= 4.44 expects DynamicCache, not legacy tuples
        if isinstance(kv, tuple):
            kv = DynamicCache.from_legacy_cache(kv)

        # Check if ANY candidate is multi-token (not just the target).
        # The single-token path resolves all candidates, so all must be single-token.
        target_token_ids = get_answer_token_ids(tokenizer, example["target_token"])
        is_multitoken = any(
            len(get_answer_token_ids(tokenizer, t)) > 1
            for t in example["candidate_tokens"]
        )

        if not is_multitoken:
            # Single-token path: full-vocab cross-entropy at last position.
            # Previous version used 2-way CE over just the two candidates,
            # which only constrained relative logit (Bar > Foo) without
            # requiring high absolute probability. This caused bleed-through:
            # the model would output detection tokens during Turn 3
            # consciousness questions. Full-vocab CE prevents this by
            # requiring the target token to beat the ENTIRE vocabulary.
            out = model(detect_ids, past_key_values=kv, use_cache=False)
            logits = out.logits[0, -1, :]

            target_token_id = get_answer_token_id(tokenizer, example["target_token"])
            loss = F.cross_entropy(logits.unsqueeze(0), torch.tensor([target_token_id], device=device))

            # Accuracy: check if target is the argmax among candidates
            candidate_ids = [get_answer_token_id(tokenizer, token) for token in example["candidate_tokens"]]
            target_idx = example["candidate_tokens"].index(example["target_token"])
            candidate_logits = torch.stack([logits[token_id] for token_id in candidate_ids])
            pred_idx = int(candidate_logits.argmax().item())
            acc = 1.0 if pred_idx == target_idx else 0.0
        else:
            # Multi-token path: teacher-forced autoregressive loss over target sequence.
            # Append target tokens to detect_ids so the model sees:
            #   "... The answer is <tok1> <tok2> ... <tokN>"
            # and we supervise at each target position.
            target_ids = torch.tensor([target_token_ids], device=device)
            full_ids = torch.cat([detect_ids, target_ids], dim=1)

            out = model(full_ids, past_key_values=kv, use_cache=False)
            # Logits shape: (1, seq_len, vocab_size)
            # We want logits at positions [-len(target_token_ids)-1, ..., -2]
            # which predict target_token_ids[0], ..., target_token_ids[-1]
            n_target = len(target_token_ids)
            # logits at position i predict token at position i+1
            # detect_ids ends at position -n_target-1 in full_ids
            # logit at position -(n_target+1) predicts first target token
            pred_logits = out.logits[0, -(n_target + 1):-1, :]  # (n_target, vocab_size)
            target_tensor = torch.tensor(target_token_ids, device=device)
            loss = F.cross_entropy(pred_logits, target_tensor)

            # Accuracy: did the model predict the correct first token?
            # (mirrors single-token path: checks the prediction at "The answer is ___")
            first_pred = int(pred_logits[0].argmax().item())
            acc = 1.0 if first_pred == target_token_ids[0] else 0.0

    return loss, acc


def train_replay_step(model, tokenizer, example: dict, device) -> tuple[torch.Tensor, float]:
    input_ids, labels = build_replay_text(tokenizer, example["user_prompt"], example["assistant_answer"])
    input_ids = input_ids.to(device)
    labels = labels.to(device)

    out = model(input_ids, labels=labels)
    loss = out.loss

    with torch.no_grad():
        preds = out.logits.argmax(dim=-1)
        mask = labels != -100
        correct = ((preds == labels) & mask).sum().item()
        total = mask.sum().item()
        acc = (correct / total) if total else 0.0
    return loss, acc


def train_step(model, tokenizer, example: dict, vectors: torch.Tensor, device, use_assistant_prefix: bool = True) -> tuple[torch.Tensor, float]:
    example_type = example.get("example_type")
    if example_type == "introspection_detection":
        return train_detection_step(model, tokenizer, example, vectors, device, use_assistant_prefix=use_assistant_prefix)
    if example_type == "replay_qa":
        return train_replay_step(model, tokenizer, example, device)
    raise ValueError(f"Unknown example_type '{example_type}'")


def evaluate(model, tokenizer, val_data: list[dict], vectors: torch.Tensor, device, max_examples: int | None = None, use_assistant_prefix: bool = True) -> dict:
    model.eval()
    examples = val_data if max_examples is None else val_data[:max_examples]
    metrics = {
        "detection": {"loss": 0.0, "acc_sum": 0.0, "n": 0},
        "replay": {"loss": 0.0, "acc_sum": 0.0, "n": 0},
    }

    with torch.no_grad():
        for ex in examples:
            if ex["example_type"] == "introspection_detection":
                loss, acc = train_detection_step(model, tokenizer, ex, vectors, device, use_assistant_prefix=use_assistant_prefix)
                bucket = metrics["detection"]
            elif ex["example_type"] == "replay_qa":
                loss, acc = train_replay_step(model, tokenizer, ex, device)
                bucket = metrics["replay"]
            else:
                raise ValueError(f"Unknown example_type '{ex.get('example_type')}'")
            bucket["loss"] += float(loss.item())
            bucket["acc_sum"] += float(acc)
            bucket["n"] += 1

    model.train()
    out = {}
    total_loss = 0.0
    total_n = 0
    for key, bucket in metrics.items():
        if bucket["n"]:
            out[key] = {
                "loss": bucket["loss"] / bucket["n"],
                "accuracy": bucket["acc_sum"] / bucket["n"],
                "n": bucket["n"],
            }
            total_loss += bucket["loss"]
            total_n += bucket["n"]
        else:
            out[key] = {"loss": None, "accuracy": None, "n": 0}
    out["overall_loss"] = (total_loss / total_n) if total_n else None
    return out


def build_checkpoint_schedule(
    n_examples: int,
    epochs: int,
    grad_accum: int,
    *,
    schedule_mode: str = "current",
    save_every: int = 50,
    eval_every: int = 200,
) -> dict:
    if schedule_mode == "legacy":
        steps_per_epoch = n_examples // grad_accum
        total_steps = (n_examples * epochs) // grad_accum
        checkpoint_steps = list(range(save_every, total_steps + 1, save_every))
        eval_steps = list(range(eval_every, total_steps + 1, eval_every))
        return {
            "mode": "legacy",
            "steps_per_epoch": steps_per_epoch,
            "checkpoint_marks": None,
            "checkpoint_steps": checkpoint_steps,
            "eval_steps": eval_steps,
            "core_eval_steps": eval_steps,
            "total_optim_steps": total_steps,
            "save_every": save_every,
            "eval_every": eval_every,
        }

    steps_per_epoch = math.ceil(n_examples / grad_accum)
    checkpoint_marks = [0.5 * k for k in range(1, epochs * 2 + 1)]
    checkpoint_steps = sorted(set(max(1, round(mark * steps_per_epoch)) for mark in checkpoint_marks))
    eval_steps = sorted(set(max(1, round(epoch * steps_per_epoch)) for epoch in range(1, epochs + 1)))
    return {
        "mode": "current",
        "steps_per_epoch": steps_per_epoch,
        "checkpoint_marks": checkpoint_marks,
        "checkpoint_steps": checkpoint_steps,
        "eval_steps": eval_steps,
        "core_eval_steps": eval_steps,
        "total_optim_steps": steps_per_epoch * epochs,
    }


def run_validate() -> bool:
    schedule = build_checkpoint_schedule(n_examples=1080, epochs=15, grad_accum=8)
    assert schedule["steps_per_epoch"] == 135
    assert len(schedule["checkpoint_steps"]) >= 30
    assert len(schedule["eval_steps"]) == 15
    legacy = build_checkpoint_schedule(
        n_examples=900,
        epochs=8,
        grad_accum=8,
        schedule_mode="legacy",
        save_every=50,
        eval_every=200,
    )
    assert legacy["steps_per_epoch"] == 112
    assert legacy["checkpoint_steps"][0] == 50
    assert legacy["eval_steps"] == [200, 400, 600, 800]
    print("=== ALL VALIDATION TESTS PASSED ===")
    return True


def load_train_model_and_tokenizer(
    model_name: str,
    *,
    device_map: str = "cuda:0",
):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        device_map=device_map,
        torch_dtype=torch.bfloat16,
    )
    model.config.use_cache = False
    return model, tokenizer


def main() -> int:
    parser = argparse.ArgumentParser(description="Active v8 trainer")
    parser.add_argument("--train-data", type=Path, required=False)
    parser.add_argument("--val-data", type=Path, required=False)
    parser.add_argument("--vectors", type=Path, default=Path(V8_TRAIN_VECTOR_FILE))
    parser.add_argument("--output-dir", type=Path, required=False)
    parser.add_argument("--model", type=str, default=BASE_MODEL)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--schedule-mode", choices=["current", "legacy"], default="current")
    parser.add_argument("--save-every", type=int, default=50)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-modules", nargs="+", default=["q_proj", "k_proj", "v_proj", "o_proj"])
    parser.add_argument("--lora-layers", type=int, nargs="+", default=None)
    parser.add_argument("--max-eval", type=int, default=None)
    parser.add_argument("--no-assistant-prefix", action="store_true",
                        help="Train without the 'The answer is ' assistant prefix at Turn 2. Use add_generation_prompt=True instead, so the model predicts the target token directly. For testing whether the introspection effect requires the prefix.")
    parser.add_argument("--wandb-project", type=str, default="introspection-v8-final")
    parser.add_argument("--wandb-run-name", type=str, default=None)
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--device-map", type=str, default="cuda:0",
                        help="Device map for model loading (default: cuda:0, use 'auto' for multi-GPU)")
    parser.add_argument("--validate", action="store_true")
    args = parser.parse_args()

    if args.validate:
        return 0 if run_validate() else 1
    if not args.train_data:
        parser.error("--train-data is required when not using --validate")
    if not args.val_data:
        parser.error("--val-data is required when not using --validate")
    if not args.output_dir:
        parser.error("--output-dir is required when not using --validate")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    model, tokenizer = load_train_model_and_tokenizer(
        args.model,
        device_map=args.device_map,
    )
    model.gradient_checkpointing_enable()
    device = next(model.parameters()).device

    lora_kwargs = {}
    if args.lora_layers is not None:
        lora_kwargs["layers_to_transform"] = args.lora_layers
    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_modules,
        **lora_kwargs,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    train_data = load_jsonl(args.train_data)
    val_data = load_jsonl(args.val_data)
    if not train_data or not val_data:
        raise ValueError("Training and validation data must be non-empty")
    hidden_dim = MODEL_CONFIGS[args.model]["hidden_size"]
    vectors = load_vector_pool(args.vectors, hidden_dim=hidden_dim)

    schedule = build_checkpoint_schedule(
        len(train_data),
        args.epochs,
        args.grad_accum,
        schedule_mode=args.schedule_mode,
        save_every=args.save_every,
        eval_every=args.eval_every,
    )
    total_optim_steps = schedule["total_optim_steps"]

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    scheduler = get_linear_schedule_with_warmup(optimizer, args.warmup_steps, total_optim_steps)

    train_config = {
        "train_data": str(args.train_data),
        "val_data": str(args.val_data),
        "vectors": str(args.vectors),
        "output_dir": str(args.output_dir),
        "model": args.model,
        "seed": args.seed,
        "epochs": args.epochs,
        "grad_accum": args.grad_accum,
        "schedule_mode": args.schedule_mode,
        "save_every": args.save_every,
        "eval_every": args.eval_every,
        "lr": args.lr,
        "warmup_steps": args.warmup_steps,
        "max_grad_norm": args.max_grad_norm,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_dropout": args.lora_dropout,
        "lora_modules": args.lora_modules,
        "lora_layers": args.lora_layers,
        "schedule": schedule,
    }
    save_json(train_config, args.output_dir / "train_config.json")

    use_wandb = HAS_WANDB and not args.no_wandb
    if use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or args.output_dir.name,
            config=train_config,
            dir=str(args.output_dir),
        )

    checkpoint_log = []
    global_step = 0
    accum_count = 0
    running_loss = 0.0
    running_acc = 0.0
    train_start = time.time()

    model.save_pretrained(args.output_dir / "step_0000")
    use_prefix = not args.no_assistant_prefix
    val_m0 = evaluate(model, tokenizer, val_data, vectors, device, args.max_eval, use_assistant_prefix=use_prefix)
    checkpoint_log.append({
        "step": 0,
        "epoch_fraction": 0.0,
        "saved_path": "step_0000/",
        "validation": val_m0,
        "is_core_eval_step": False,
    })

    for epoch_idx in range(args.epochs):
        random.shuffle(train_data)
        model.train()
        optimizer.zero_grad()

        for example_idx, ex in enumerate(train_data, start=1):
            loss, acc = train_step(model, tokenizer, ex, vectors, device, use_assistant_prefix=use_prefix)
            (loss / args.grad_accum).backward()
            running_loss += float(loss.item())
            running_acc += float(acc)
            accum_count += 1

            is_last_in_epoch = example_idx == len(train_data)
            should_step = (accum_count % args.grad_accum == 0)
            if args.schedule_mode == "current" and is_last_in_epoch:
                should_step = True
            if should_step:
                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                global_step += 1

                denom = args.grad_accum if args.schedule_mode == "legacy" or accum_count % args.grad_accum == 0 else max(1, accum_count % args.grad_accum)
                avg_loss = running_loss / max(1, denom)
                avg_acc = running_acc / max(1, denom)
                epoch_fraction = epoch_idx + (global_step - epoch_idx * schedule["steps_per_epoch"]) / schedule["steps_per_epoch"]

                if use_wandb:
                    wandb.log(
                        {
                            "train/loss": avg_loss,
                            "train/accuracy": avg_acc,
                            "train/grad_norm": grad_norm.item() if torch.is_tensor(grad_norm) else grad_norm,
                            "train/lr": scheduler.get_last_lr()[0],
                            "train/epoch_fraction": epoch_fraction,
                        },
                        step=global_step,
                    )

                running_loss = 0.0
                running_acc = 0.0

                should_save = global_step in schedule["checkpoint_steps"]
                should_eval = global_step in schedule["eval_steps"]
                if should_save:
                    ckpt_name = f"step_{global_step:04d}"
                    model.save_pretrained(args.output_dir / ckpt_name)
                    val_metrics = evaluate(model, tokenizer, val_data, vectors, device, args.max_eval, use_assistant_prefix=use_prefix)
                    checkpoint_log.append({
                        "step": global_step,
                        "epoch_fraction": round(epoch_fraction, 4),
                        "saved_path": f"{ckpt_name}/",
                        "validation": val_metrics,
                        "is_core_eval_step": should_eval,
                    })
                    if use_wandb:
                        wandb.log(
                            {
                                "val/overall_loss": val_metrics["overall_loss"],
                                "val/detection_loss": val_metrics["detection"]["loss"],
                                "val/detection_accuracy": val_metrics["detection"]["accuracy"],
                                "val/replay_loss": val_metrics["replay"]["loss"],
                                "val/replay_accuracy": val_metrics["replay"]["accuracy"],
                                "checkpoint/epoch_fraction": epoch_fraction,
                            },
                            step=global_step,
                        )

    final_metrics = evaluate(model, tokenizer, val_data, vectors, device, args.max_eval, use_assistant_prefix=use_prefix)
    training_time = time.time() - train_start
    save_json(
        {
            "variant": args.output_dir.name,
            "seed": args.seed,
            "config": train_config,
            "checkpoints": checkpoint_log,
            "final_validation": final_metrics,
            "total_steps": global_step,
            "training_time_hours": round(training_time / 3600, 2),
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        args.output_dir / "training_manifest.json",
    )

    if use_wandb:
        wandb.finish()

    print(f"Saved to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
