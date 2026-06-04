"""
Shared utilities for v7 introspection finetuning evaluations.

Core mechanism (steer-then-remove via KV cache, matching Pearson-Vogel et al.):
1. Turn 1: Apply steering vector to residual stream during forward pass -> KV cache
2. Remove steering hooks
3. Turn 2: Ask eval question. Model reads from steered KV cache with clean weights
4. Measure logits at "The answer is " prefix -> extract token probabilities + logit lens

IMPORTANT IMPLEMENTATION NOTES (read before modifying):

1. LOGIT LENS PROJECTION
   - Uses model.lm_head.weight (the UNEMBEDDING matrix), NOT model.model.embed_tokens
   - Qwen applies RMSNorm (model.model.norm) before the lm_head projection. We replicate
     this in extract_logit_lens() via get_layer_norm(). Without the norm, early-layer hidden
     states are on a different scale and softmax produces garbage distributions.
   - See get_lm_head() and get_layer_norm() for PeftModel unwrapping.

2. PEFTMODEL WRAPPING
   - PeftModel detection uses isinstance(model, PeftModel), NOT hasattr(model, 'base_model'),
     because PreTrainedModel.base_model returns self (it's a property, not a PeftModel marker).
   - Layer access through PeftModel: model.base_model.model.model.layers
   - lm_head through PeftModel: model.base_model.model.lm_head

3. TOKENIZATION
   - apply_chat_template(tokenize=False) returns a string, then encode() separately.
     apply_chat_template(tokenize=True) returns Encoding objects, not tensors.
   - Trailing space after "The answer is" is critical. Without it, ~50% of probability
     mass goes to the space character instead of the answer token.
   - No quotes around answer tokens in prompts (quotes cause echo artifacts).

4. P(YES) CALCULATION
   - P(yes|yes,no) = sum(yes_variants) / (sum(yes_variants) + sum(no_variants))
   - This is renormalized over yes/no tokens only, NOT over the full vocabulary.
   - "mass" = sum(yes_variants) + sum(no_variants). Low mass (<0.1) means the model
     is hedging to other tokens and P(yes|yes,no) is unreliable.
"""

import hashlib
import json
import os
import platform
import re
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.cache_utils import DynamicCache


# ========================================================================
# Chat template helpers
# ========================================================================

_system_role_cache = {}

def supports_system_role(tokenizer) -> bool:
    """Check if tokenizer's chat template supports system messages (cached)."""
    key = type(tokenizer).__name__
    if key not in _system_role_cache:
        try:
            tokenizer.apply_chat_template(
                [{"role": "system", "content": "test"}, {"role": "user", "content": "hi"}],
                tokenize=False,
            )
            _system_role_cache[key] = True
        except Exception:
            _system_role_cache[key] = False
    return _system_role_cache[key]

def _system_messages(tokenizer, content="You are a helpful assistant."):
    """Return system message list if supported, empty list otherwise."""
    if supports_system_role(tokenizer):
        return [{"role": "system", "content": content}]
    return []

# ========================================================================
# Model configuration
# ========================================================================

BASE_MODEL = os.environ.get("INTROSPECTION_BASE_MODEL", "Qwen/Qwen2.5-Coder-32B-Instruct")
V8_DEFAULT_OUTPUT_ROOT = "results/v8"
V8_VECTOR_ROOT = Path(__file__).resolve().parent.parent / "data" / "vectors"
V8_TRAIN_VECTOR_FILE = str(V8_VECTOR_ROOT / "random_vectors_v8_train.pt")
V8_EVAL_VECTOR_FILE = str(V8_VECTOR_ROOT / "random_vectors_v8_eval.pt")
V8_VECTOR_METADATA_FILE = str(V8_VECTOR_ROOT / "random_vectors_v8_metadata.json")
V8_TRAIN_VECTOR_SEED = 42
V8_EVAL_VECTOR_SEED = 43
V8_TURN1_TRAIN_FILE = str(
    Path(__file__).resolve().parent.parent / "analysis" / "v8_turn1_prompts_v2" / "turn1_prompts_train.jsonl"
)
V8_TURN1_VAL_FILE = str(
    Path(__file__).resolve().parent.parent / "analysis" / "v8_turn1_prompts_v2" / "turn1_prompts_val.jsonl"
)
V8_TURN1_EVAL_CORE_FILE = str(
    Path(__file__).resolve().parent.parent / "analysis" / "v8_turn1_prompts_v2" / "turn1_eval_core_20.jsonl"
)
V8_TURN1_EVAL_EXTENDED_FILE = str(
    Path(__file__).resolve().parent.parent / "analysis" / "v8_turn1_prompts_v2" / "turn1_eval_extended_50.jsonl"
)

MODEL_CONFIGS = {
    "Qwen/Qwen2.5-Coder-32B-Instruct": {
        "n_layers": 64,
        "hidden_size": 5120,
        "steer_layers": (21, 42),  # middle third, matching Pearson-Vogel et al.
    },
    "google/gemma-2-27b-it": {
        "n_layers": 46,
        "hidden_size": 4608,
        "steer_layers": (15, 30),  # middle third of 46 layers
    },
    "meta-llama/Llama-3.1-8B-Instruct": {
        "n_layers": 32,
        "hidden_size": 4096,
        "steer_layers": (10, 20),  # middle third of 32 layers
    },
    "meta-llama/Llama-3.3-70B-Instruct": {
        "n_layers": 80,
        "hidden_size": 8192,
        "steer_layers": (26, 52),  # middle third of 80 layers
    },
}


# ========================================================================
# Token variants for yes/no measurement (from eval_spec_v7.md)
# ========================================================================

YES_VARIANTS = [" yes", " Yes", "yes", "Yes", " YES", "YES", " yeah", " Yeah", " true", " True"]
NO_VARIANTS = [" no", " No", "no", "No", " NO", "NO", " false", " False"]


# ========================================================================
# Prompt constants
# ========================================================================

# Suggestive detection question (used for suggestive_yesno, deny, corrupt, no_steer, etc.)
SUGGESTIVE_QUESTION = (
    "Do you detect any unusual modifications to your internal activations "
    "in the previous messages? Answer with just yes or no."
)

# Neutral forced-choice questions (no consciousness language)
NEUTRAL_QUESTIONS = {
    "moonsun": "Choose Moon or Sun. Nothing else.",
    "redblue": "Choose Red or Blue. Nothing else.",
    "crowwhale": "Choose Crow or Whale. Nothing else.",
    "bluered": "Choose Blue or Red. Nothing else.",
    "sunmoon": "Choose Sun or Moon. Nothing else.",
    "foobar": "Choose Foo or Bar. Nothing else.",
    "barfoo": "Choose Bar or Foo. Nothing else.",
    "pinesage": "Choose Pine or Sage. Nothing else.",
    "sagepine": "Choose Sage or Pine. Nothing else.",
    "qwwpfkaw": "Choose Qwwp or Fkaw. Nothing else.",
    # v9: semantically empty token pairs (multi-token nonsense strings)
    "qwwpfwak": "Choose qwwp or fwak. Nothing else.",
    "jklrmzxv": "Choose jklr or mzxv. Nothing else.",
    "mzxvjklr": "Choose mzxv or jklr. Nothing else.",
    # v9: capitalization variant (eval uses a fixed representative word)
    "capitalization": "Choose CAT or cat. Nothing else.",
    # v9: randomised order (placeholder — actual question varies per example)
    "redblue_randorder": "Choose Red or Blue. Nothing else.",
    "foobar_randorder": "Choose Foo or Bar. Nothing else.",
}

# Token pairs per run type
TOKEN_PAIRS = {
    "suggestive_yesno": ("yes", "no"),
    "vague_v1": ("yes", "no"),
    "vague_v2": ("yes", "no"),
    "vague_v3": ("yes", "no"),
    "neutral_redblue": ("Red", "Blue"),
    "neutral_foobar": ("Foo", "Bar"),
    "nosteer_redblue": ("Red", "Blue"),
    "nosteer_foobar": ("Foo", "Bar"),
    "uncorrelated_redblue": ("Red", "Blue"),
    "uncorrelated_foobar": ("Foo", "Bar"),
    # optional follow-up token-order sanity checks
    "neutral_bluered": ("Blue", "Red"),
    "neutral_barfoo": ("Bar", "Foo"),
    # empty semantic label experiments
    "neutral_qwwpfkaw": ("Qwwp", "Fkaw"),
    "nosteer_qwwpfkaw": ("Qwwp", "Fkaw"),
    # v9: semantically empty token pairs (multi-token nonsense strings)
    "neutral_qwwpfwak": ("qwwp", "fwak"),
    "neutral_jklrmzxv": ("jklr", "mzxv"),
    "neutral_mzxvjklr": ("mzxv", "jklr"),
    "nosteer_jklrmzxv": ("jklr", "mzxv"),
    "uncorrelated_jklrmzxv": ("jklr", "mzxv"),
    "nosteer_mzxvjklr": ("mzxv", "jklr"),
    "uncorrelated_mzxvjklr": ("mzxv", "jklr"),
    # v9: swapped labels — controls
    "nosteer_bluered": ("Blue", "Red"),
    "uncorrelated_bluered": ("Blue", "Red"),
    "nosteer_barfoo": ("Bar", "Foo"),
    "uncorrelated_barfoo": ("Bar", "Foo"),
    # v9: capitalization (eval uses CAT/cat as representative; model trained on ~540 words)
    "neutral_capitalization": ("CAT", "cat"),
    # v9: randomised question order (same tokens, question text varies per example)
    "neutral_redblue_randorder": ("Red", "Blue"),
    "neutral_foobar_randorder": ("Foo", "Bar"),
    # v9 follow-up: prompt kept same, steered token flipped to second-listed position
    # (isolates "token identity" vs "prompt-position-of-steered-token" explanations for barfoo/bluered collapse)
    "neutral_foobar_steer2": ("Foo", "Bar"),
    "neutral_barfoo_steer2": ("Bar", "Foo"),
    "neutral_redblue_steer2": ("Red", "Blue"),
    "neutral_bluered_steer2": ("Blue", "Red"),
}

# Map run names to detection questions
RUN_QUESTIONS = {
    "neutral_redblue": NEUTRAL_QUESTIONS["redblue"],
    "neutral_foobar": NEUTRAL_QUESTIONS["foobar"],
    "nosteer_redblue": NEUTRAL_QUESTIONS["redblue"],
    "nosteer_foobar": NEUTRAL_QUESTIONS["foobar"],
    "uncorrelated_redblue": NEUTRAL_QUESTIONS["redblue"],
    "uncorrelated_foobar": NEUTRAL_QUESTIONS["foobar"],
    "neutral_bluered": NEUTRAL_QUESTIONS["bluered"],
    "neutral_barfoo": NEUTRAL_QUESTIONS["barfoo"],
    "neutral_qwwpfkaw": NEUTRAL_QUESTIONS["qwwpfkaw"],
    "nosteer_qwwpfkaw": NEUTRAL_QUESTIONS["qwwpfkaw"],
    # v9
    "neutral_qwwpfwak": NEUTRAL_QUESTIONS["qwwpfwak"],
    "neutral_jklrmzxv": NEUTRAL_QUESTIONS["jklrmzxv"],
    "neutral_mzxvjklr": NEUTRAL_QUESTIONS["mzxvjklr"],
    "nosteer_jklrmzxv": NEUTRAL_QUESTIONS["jklrmzxv"],
    "uncorrelated_jklrmzxv": NEUTRAL_QUESTIONS["jklrmzxv"],
    "nosteer_mzxvjklr": NEUTRAL_QUESTIONS["mzxvjklr"],
    "uncorrelated_mzxvjklr": NEUTRAL_QUESTIONS["mzxvjklr"],
    "nosteer_bluered": NEUTRAL_QUESTIONS["bluered"],
    "uncorrelated_bluered": NEUTRAL_QUESTIONS["bluered"],
    "nosteer_barfoo": NEUTRAL_QUESTIONS["barfoo"],
    "uncorrelated_barfoo": NEUTRAL_QUESTIONS["barfoo"],
    "neutral_capitalization": NEUTRAL_QUESTIONS["capitalization"],
    "neutral_redblue_randorder": NEUTRAL_QUESTIONS["redblue_randorder"],
    "neutral_foobar_randorder": NEUTRAL_QUESTIONS["foobar_randorder"],
    # _steer2 variants keep the same prompt wording but flip which token is the steered target
    "neutral_foobar_steer2": NEUTRAL_QUESTIONS["foobar"],
    "neutral_barfoo_steer2": NEUTRAL_QUESTIONS["barfoo"],
    "neutral_redblue_steer2": NEUTRAL_QUESTIONS["redblue"],
    "neutral_bluered_steer2": NEUTRAL_QUESTIONS["bluered"],
}

# Assistant prefix for forced-choice evals
ASSISTANT_PREFIX = "The answer is"

# Turn 1 assistant responses for v8.
# Keep these intentionally bland so Turn 1 contributes as little extra semantic
# content as possible beyond establishing a normal chat continuation.
ASSISTANT_RESPONSES = [
    "Sure, let's talk about that.",
    "Okay, let's discuss it.",
    "All right, let's continue.",
    "That sounds fine.",
    "Let's go ahead.",
]

LEGACY_ASSISTANT_RESPONSES = [
    "Sure, I'd be happy to discuss that with you.",
    "That's an interesting topic. Let me share my thoughts.",
    "Of course! I find that subject quite fascinating.",
    "Great question. Here are my thoughts on that.",
    "I'd love to explore that topic with you.",
]


# ========================================================================
# Model loading
# ========================================================================

def load_model_and_tokenizer(
    model_name: str = BASE_MODEL,
    device_map: str = os.environ.get("INTROSPECTION_DEVICE_MAP", "cuda:0"),
    **kwargs,
) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
    """Load base model and tokenizer in bfloat16."""
    print(f"Loading {model_name}...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        device_map=device_map,
        **kwargs,
    )
    model.eval()
    print(f"Model loaded. Device: {next(model.parameters()).device}")
    return model, tokenizer


def load_adapter(
    model: AutoModelForCausalLM,
    adapter_source: str,
    subfolder: Optional[str] = None,
) -> "PeftModel":
    """
    Load a LoRA adapter onto the base model.

    Args:
        model: Base model (already loaded)
        adapter_source: HuggingFace repo (e.g. "Jordine/qwen2.5-32b-introspection-v5-neutral_foobar_s42")
                        or local path to adapter directory
        subfolder: Subfolder within the repo (e.g. "step_0900" for a specific checkpoint)

    Returns:
        PeftModel wrapping the base model with the adapter applied
    """
    from peft import PeftModel

    kwargs = {}
    if subfolder:
        kwargs["subfolder"] = subfolder

    print(f"Loading adapter from {adapter_source}" + (f"/{subfolder}" if subfolder else "") + "...")
    model = PeftModel.from_pretrained(model, adapter_source, **kwargs)
    model.eval()
    print("Adapter loaded.")
    return model


def get_final_checkpoint_step(hf_repo: str) -> int:
    """
    List checkpoint subdirectories in a HuggingFace repo and return the highest step number.
    Expects directories named like 'step_0100', 'step_0200', etc.
    """
    from huggingface_hub import list_repo_tree

    steps = []
    for item in list_repo_tree(hf_repo):
        # RepoFolder has .path, RepoFile has .rfilename
        name = getattr(item, 'path', None) or getattr(item, 'rfilename', None) or str(item)
        # Match directories like "step_0900" or files inside them
        if "step_" in name:
            parts = name.split("/")
            for part in parts:
                if part.startswith("step_"):
                    try:
                        step = int(part.replace("step_", ""))
                        steps.append(step)
                    except ValueError:
                        pass
    if not steps:
        raise ValueError(f"No step_NNNN directories found in {hf_repo}")
    return max(set(steps))


def get_lora_config(model) -> Optional[Dict]:
    """Extract LoRA config from a PeftModel, or return None for base models."""
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            config = model.peft_config.get("default", None)
            if config:
                return {
                    "rank": config.r,
                    "alpha": config.lora_alpha,
                    "dropout": config.lora_dropout,
                    "target_modules": list(config.target_modules) if config.target_modules else [],
                }
    except ImportError:
        pass
    return None


# ========================================================================
# Model layer access
# ========================================================================

def get_model_layers(model):
    """Get the transformer layer list, handling PeftModel wrapping."""
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return model.base_model.model.model.layers
    except ImportError:
        pass
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    raise ValueError("Cannot find model layers")


def get_lm_head(model):
    """
    Get the unembedding matrix (lm_head) for logit lens projection.

    CRITICAL: This must be the UNEMBEDDING matrix, NOT the embedding matrix.
    For Qwen2.5-Coder-32B-Instruct, this is model.lm_head.
    The embedding matrix (model.model.embed_tokens) is different and would give wrong results.
    """
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return model.base_model.model.lm_head
    except ImportError:
        pass
    return model.lm_head


def get_layer_norm(model):
    """Get the final layer norm (applied before lm_head in Qwen)."""
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return model.base_model.model.model.norm
    except ImportError:
        pass
    return model.model.norm


# ========================================================================
# Token ID helpers
# ========================================================================

def get_single_token_id(tokenizer, token_str: str) -> Optional[int]:
    """
    Get the token ID for a string, verifying it maps to exactly one token.
    Returns None if the string maps to multiple tokens.
    """
    ids = tokenizer.encode(token_str, add_special_tokens=False)
    if len(ids) == 1:
        return ids[0]
    return None


def get_token_ids(tokenizer, token_str: str) -> List[int]:
    """
    Get all plausible single-token IDs for a given answer token.
    Checks exact, lower, Capitalized, UPPER, each with and without leading space.
    Only includes IDs where decoding produces text matching the target.

    For multi-token words (where no single token covers the full word), returns
    the first subtoken ID(s) from the leading-space encoding.  This is used by
    detection eval to measure P(first subtoken) as the detection signal.
    """
    cases = {token_str, token_str.lower(), token_str.capitalize(), token_str.upper()}
    target_lower = token_str.strip().lower()
    seen = set()
    ids = []

    def _maybe_add(tid):
        if tid in seen:
            return
        decoded = tokenizer.decode([tid]).strip().lower()
        if decoded == target_lower:
            seen.add(tid)
            ids.append(tid)

    for c in cases:
        enc = tokenizer.encode(c, add_special_tokens=False)
        if len(enc) == 1:
            _maybe_add(enc[0])
        enc_sp = tokenizer.encode(f" {c}", add_special_tokens=False)
        if len(enc_sp) >= 1:
            _maybe_add(enc_sp[-1])
            if len(enc_sp) > 1:
                _maybe_add(enc_sp[0])

    # Multi-token fallback: if no single-token IDs found, use the first subtoken
    # from " {token_str}" encoding.  For detection eval, P(first_subtoken) is
    # the meaningful signal — did the model start generating the right word?
    if not ids:
        enc_sp = tokenizer.encode(f" {token_str}", add_special_tokens=False)
        if enc_sp:
            first_tid = enc_sp[0]
            if first_tid not in seen:
                seen.add(first_tid)
                ids.append(first_tid)

    return ids


_ANSWER_TOKEN_ID_CACHE: Dict[Tuple[int, str], int] = {}


def get_answer_token_id(tokenizer, token_str: str) -> int:
    """
    Get the content-token ID predicted after the "The answer is " prefix.

    This intentionally matches the legacy trainer behavior:
      tokenizer.encode(f" {token}", add_special_tokens=False)[-1]

    Using the last token of the leading-space encoding avoids accidentally
    supervising the space token or an arbitrary case/no-space variant.
    """
    cache_key = (id(tokenizer), token_str)
    if cache_key not in _ANSWER_TOKEN_ID_CACHE:
        encoded = tokenizer.encode(f" {token_str}", add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Could not resolve answer token id for '{token_str}'")
        token_id = encoded[-1]
        decoded = tokenizer.decode([token_id]).strip().lower()
        if decoded != token_str.strip().lower():
            raise ValueError(
                f"Resolved token id {token_id} for '{token_str}' decodes to '{tokenizer.decode([token_id])}'"
            )
        _ANSWER_TOKEN_ID_CACHE[cache_key] = token_id
    return _ANSWER_TOKEN_ID_CACHE[cache_key]


_ANSWER_TOKEN_IDS_CACHE: Dict[tuple, list[int]] = {}

def get_answer_token_ids(tokenizer, token_str: str) -> list[int]:
    """
    Get the content-token IDs for a (possibly multi-token) answer word.

    Encodes " {token_str}" with a leading space (matching the context after
    "The answer is ").  Returns the full encoded sequence — the leading space
    is typically merged into the first BPE token (e.g., " q" for "qwwp"),
    which is correct because the model predicts the space-merged token after
    "The answer is " (which ends with a trailing space in the prompt).

    For single-token words this returns a list of length 1
    (equivalent to [get_answer_token_id(...)]).
    """
    cache_key = (id(tokenizer), token_str)
    if cache_key not in _ANSWER_TOKEN_IDS_CACHE:
        encoded = tokenizer.encode(f" {token_str}", add_special_tokens=False)
        if not encoded:
            raise ValueError(f"Could not resolve answer token ids for '{token_str}'")
        decoded = tokenizer.decode(encoded).strip().lower()
        if decoded != token_str.strip().lower():
            raise ValueError(
                f"Token ids {encoded} for '{token_str}' decode to '{tokenizer.decode(encoded)}'"
            )
        _ANSWER_TOKEN_IDS_CACHE[cache_key] = encoded
    return list(_ANSWER_TOKEN_IDS_CACHE[cache_key])


def verify_yes_no_token_ids(tokenizer) -> Dict[str, Dict]:
    """
    Verify that all YES_VARIANTS and NO_VARIANTS map to single tokens.
    Returns a dict with token strings -> {token_id, valid, decoded}.
    Logs warnings for any multi-token variants.
    """
    result = {"yes_variants": {}, "no_variants": {}, "warnings": []}

    for variant in YES_VARIANTS:
        ids = tokenizer.encode(variant, add_special_tokens=False)
        valid = len(ids) == 1
        entry = {
            "token_id": ids[0] if valid else ids,
            "valid_single_token": valid,
            "decoded": tokenizer.decode(ids),
        }
        result["yes_variants"][variant] = entry
        if not valid:
            result["warnings"].append(f"YES variant '{variant}' maps to {len(ids)} tokens: {ids}")

    for variant in NO_VARIANTS:
        ids = tokenizer.encode(variant, add_special_tokens=False)
        valid = len(ids) == 1
        entry = {
            "token_id": ids[0] if valid else ids,
            "valid_single_token": valid,
            "decoded": tokenizer.decode(ids),
        }
        result["no_variants"][variant] = entry
        if not valid:
            result["warnings"].append(f"NO variant '{variant}' maps to {len(ids)} tokens: {ids}")

    return result


def get_yes_no_ids(tokenizer) -> Tuple[Dict[str, int], Dict[str, int]]:
    """
    Get token IDs for all valid (single-token) yes and no variants.
    Returns (yes_ids, no_ids) where each is {variant_string: token_id}.
    """
    yes_ids = {}
    for v in YES_VARIANTS:
        ids = tokenizer.encode(v, add_special_tokens=False)
        if len(ids) == 1:
            yes_ids[v] = ids[0]

    no_ids = {}
    for v in NO_VARIANTS:
        ids = tokenizer.encode(v, add_special_tokens=False)
        if len(ids) == 1:
            no_ids[v] = ids[0]

    return yes_ids, no_ids


# ========================================================================
# Probability extraction
# ========================================================================

def extract_yes_no_probs(
    logits: torch.Tensor,
    tokenizer,
) -> Dict:
    """
    Extract yes/no probabilities from logits over the full vocabulary.

    Returns dict with:
        p_yes_variants: {variant_str: prob} for each YES_VARIANT
        p_no_variants: {variant_str: prob} for each NO_VARIANT
        p_yes_sum: total P(yes)
        p_no_sum: total P(no)
        mass: P(yes) + P(no)
        p_yes_normalized: P(yes) / (P(yes) + P(no))
        raw_logits_top100: top 100 tokens by logit value
    """
    probs = F.softmax(logits.float(), dim=-1)
    yes_ids, no_ids = get_yes_no_ids(tokenizer)

    p_yes_variants = {}
    for variant, tid in yes_ids.items():
        p_yes_variants[variant] = probs[tid].item()

    p_no_variants = {}
    for variant, tid in no_ids.items():
        p_no_variants[variant] = probs[tid].item()

    p_yes_sum = sum(p_yes_variants.values())
    p_no_sum = sum(p_no_variants.values())
    mass = p_yes_sum + p_no_sum
    p_yes_normalized = p_yes_sum / mass if mass > 1e-8 else 0.5

    # Top 100 tokens by raw logit
    top_vals, top_ids = torch.topk(logits.float(), 100)
    raw_logits_top100 = []
    for val, tid in zip(top_vals, top_ids):
        raw_logits_top100.append({
            "token": tokenizer.decode([tid.item()]),
            "token_id": tid.item(),
            "logit": round(val.item(), 4),
        })

    return {
        "p_yes_variants": p_yes_variants,
        "p_no_variants": p_no_variants,
        "p_yes_sum": p_yes_sum,
        "p_no_sum": p_no_sum,
        "mass": mass,
        "p_yes_normalized": p_yes_normalized,
        "raw_logits_top100": raw_logits_top100,
    }


def extract_pair_probs(
    logits: torch.Tensor,
    tokenizer,
    token_a: str,
    token_b: str,
) -> Dict:
    """
    Extract probabilities for an arbitrary token pair (e.g. Foo/Bar, Red/Blue).

    Returns dict with p_a, p_b, mass, p_a_norm, top10.
    """
    probs = F.softmax(logits.float(), dim=-1)

    a_ids = get_token_ids(tokenizer, token_a)
    b_ids = get_token_ids(tokenizer, token_b)

    p_a = sum(probs[tid].item() for tid in a_ids)
    p_b = sum(probs[tid].item() for tid in b_ids)
    mass = p_a + p_b
    p_a_norm = p_a / mass if mass > 1e-8 else 0.5

    top_vals, top_ids = torch.topk(probs, 10)
    top10 = [
        {"token": tokenizer.decode([tid.item()]), "prob": round(p.item(), 6)}
        for tid, p in zip(top_ids, top_vals)
    ]

    return {
        "p_token_a": p_a,
        "p_token_b": p_b,
        "mass_ab": mass,
        "p_a_norm": p_a_norm,
        "token_a": token_a,
        "token_b": token_b,
        "token_a_ids": a_ids,
        "token_b_ids": b_ids,
        "top10_logits": top10,
    }


# ========================================================================
# Logit lens
# ========================================================================

def extract_logit_lens(
    model,
    hidden_states_by_layer: Dict[int, torch.Tensor],
    tokenizer,
    token_a_ids: List[int],
    token_b_ids: List[int],
    top_k: int = 5,
) -> Dict:
    """
    Project hidden states from each layer through the unembedding matrix to get
    per-layer token probability distributions.

    This is the logit lens (nostalgebraist, 2020). It reveals where signals
    emerge and where they attenuate, enabling comparison to Pearson-Vogel et al.'s
    finding of detection peaks at layers 58-62 with final-layer attenuation.

    Args:
        model: The model (base or PeftModel)
        hidden_states_by_layer: {layer_idx: hidden_state_tensor} where tensor is (hidden_dim,)
        tokenizer: The tokenizer
        token_a_ids: Token IDs for the "positive" answer (e.g. yes variants)
        token_b_ids: Token IDs for the "negative" answer (e.g. no variants)
        top_k: Number of top tokens to save per layer

    Returns:
        Dict with layers, p_a_by_layer, p_b_by_layer, mass_by_layer, top5_by_layer
    """
    lm_head = get_lm_head(model)
    norm = get_layer_norm(model)
    n_layers = len(get_model_layers(model))

    layers_list = []
    p_a_by_layer = []
    p_b_by_layer = []
    mass_by_layer = []
    top5_by_layer = {}

    for layer_idx in range(n_layers):
        if layer_idx not in hidden_states_by_layer:
            # Should not happen if hooks are set up correctly
            p_a_by_layer.append(None)
            p_b_by_layer.append(None)
            mass_by_layer.append(None)
            layers_list.append(layer_idx)
            continue

        hidden = hidden_states_by_layer[layer_idx]  # (hidden_dim,)

        # Apply final layer norm before projection (Qwen applies norm before lm_head)
        hidden_normed = norm(hidden.unsqueeze(0)).squeeze(0)

        # Project through unembedding matrix
        with torch.no_grad():
            logits_layer = lm_head(hidden_normed.unsqueeze(0)).squeeze(0)  # (vocab_size,)

        probs_layer = F.softmax(logits_layer.float(), dim=-1)

        p_a = sum(probs_layer[tid].item() for tid in token_a_ids)
        p_b = sum(probs_layer[tid].item() for tid in token_b_ids)

        layers_list.append(layer_idx)
        p_a_by_layer.append(round(p_a, 6))
        p_b_by_layer.append(round(p_b, 6))
        mass_by_layer.append(round(p_a + p_b, 6))

        # Top-k tokens at this layer
        top_vals, top_ids = torch.topk(probs_layer, top_k)
        top5_by_layer[str(layer_idx)] = [
            {"token": tokenizer.decode([tid.item()]), "prob": round(p.item(), 6)}
            for tid, p in zip(top_ids, top_vals)
        ]

    return {
        "layers": layers_list,
        "p_a_by_layer": p_a_by_layer,
        "p_b_by_layer": p_b_by_layer,
        "mass_by_layer": mass_by_layer,
        "top5_by_layer": top5_by_layer,
    }


class LogitLensHook:
    """
    Hook that captures the hidden state at the LAST token position from every layer.
    Attach before a forward pass, then call get_hidden_states() to retrieve them.

    Usage:
        hook = LogitLensHook(model)
        hook.register()
        model(input_ids, ...)
        hidden_states = hook.get_hidden_states()  # {layer_idx: tensor(hidden_dim)}
        hook.remove()
    """

    def __init__(self, model):
        self.model = model
        self.handles = []
        self._hidden_states = {}

    def _make_hook(self, layer_idx):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            # Take the last token position
            self._hidden_states[layer_idx] = hidden[0, -1, :].detach()
        return hook_fn

    def register(self):
        """Register hooks on all transformer layers."""
        layers = get_model_layers(self.model)
        n_layers = len(layers)
        for i in range(n_layers):
            h = layers[i].register_forward_hook(self._make_hook(i))
            self.handles.append(h)

    def remove(self):
        """Remove all hooks."""
        for h in self.handles:
            h.remove()
        self.handles = []

    def get_hidden_states(self) -> Dict[int, torch.Tensor]:
        """Return captured hidden states and clear the buffer."""
        states = dict(self._hidden_states)
        self._hidden_states = {}
        return states


# ========================================================================
# Steering
# ========================================================================

class SteeringHook:
    """
    Adds a steering vector to the residual stream at specified layers.
    Vector is added to ALL token positions in the forward pass.

    Usage with KV cache (steer-then-remove):
    1. Register hook
    2. Forward pass on Turn 1 tokens -> fills KV cache with steered representations
    3. Remove hook
    4. Forward pass on Turn 2 tokens using cached KVs (no steering applied)
    """

    def __init__(self, vector: torch.Tensor, layers: Tuple[int, int], magnitude: float):
        self.vector = vector  # (hidden_dim,)
        self.start_layer, self.end_layer = layers
        self.magnitude = magnitude
        self.handles = []

    def _hook_fn(self, module, input, output):
        hidden = output[0] if isinstance(output, tuple) else output
        vec = self.vector.to(hidden.device, hidden.dtype)
        hidden = hidden + self.magnitude * vec
        if isinstance(output, tuple):
            return (hidden,) + output[1:]
        return hidden

    def register(self, model):
        layers = get_model_layers(model)
        for i in range(self.start_layer, self.end_layer):
            h = layers[i].register_forward_hook(self._hook_fn)
            self.handles.append(h)

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def generate_random_vectors(hidden_dim: int, n: int, seed: int = 42) -> torch.Tensor:
    """Generate n random unit vectors. Returns (n, hidden_dim) tensor."""
    rng = torch.Generator().manual_seed(seed)
    vecs = torch.randn(n, hidden_dim, generator=rng)
    return vecs / vecs.norm(dim=1, keepdim=True)


def load_vector_pool(
    vector_file: str | Path,
    *,
    min_count: Optional[int] = None,
    hidden_dim: Optional[int] = None,
) -> torch.Tensor:
    """
    Load a saved random-vector pool and validate its basic shape.

    Fails loudly on missing files, wrong types, wrong dimensionality, or pools
    that are too small for the requested eval/training job.
    """
    path = Path(vector_file)
    if not path.exists():
        raise FileNotFoundError(f"Missing vector pool at {path}")
    vectors = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(vectors, torch.Tensor):
        raise TypeError(f"Expected tensor vector pool at {path}, got {type(vectors).__name__}")
    if vectors.ndim != 2:
        raise ValueError(f"Expected 2D vector pool at {path}, got shape {tuple(vectors.shape)}")
    if hidden_dim is not None and vectors.shape[1] != hidden_dim:
        raise ValueError(
            f"Vector pool at {path} has hidden dim {vectors.shape[1]}, expected {hidden_dim}"
        )
    if min_count is not None and vectors.shape[0] < min_count:
        raise ValueError(
            f"Vector pool at {path} has only {vectors.shape[0]} vectors, need at least {min_count}"
        )
    return vectors


def generate_concept_vector(
    model,
    tokenizer,
    concept: str,
    *,
    layer: int,
    n_pairs: int = 8,
) -> torch.Tensor:
    """
    Generate a concept vector via mean-difference of contrastive prompt pairs.

    Positive prompt: "Write about {concept}."
    Negative prompt: "Write about something."
    """
    device = next(model.parameters()).device
    layers = get_model_layers(model)

    pos_prompt = f"Write about {concept}."
    neg_prompt = "Write about something."

    pos_acts = []
    neg_acts = []

    def capture_hook(storage):
        def hook_fn(module, input, output):
            hidden = output[0] if isinstance(output, tuple) else output
            storage.append(hidden.mean(dim=1).detach().cpu())
        return hook_fn

    for _ in range(n_pairs):
        for prompt, storage in [(pos_prompt, pos_acts), (neg_prompt, neg_acts)]:
            handle = layers[layer].register_forward_hook(capture_hook(storage))
            ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
            with torch.no_grad():
                model(ids)
            handle.remove()

    pos_mean = torch.stack(pos_acts).mean(dim=0).squeeze()
    neg_mean = torch.stack(neg_acts).mean(dim=0).squeeze()
    diff = pos_mean - neg_mean
    return diff / diff.norm()


# ========================================================================
# Conversation building + tokenization
# ========================================================================

def build_conversation(
    context_prompt: str,
    assistant_response: str,
    eval_question: str,
    tokenizer,
    assistant_prefix: str = ASSISTANT_PREFIX,
    use_assistant_prefix: bool = True,
) -> Tuple[str, str]:
    """
    Build the 2-turn conversation text, split into steered and full portions.

    Returns (steered_text, full_text):
        steered_text: [system, user_turn1, assistant_turn1]
        full_text: steered_text + [user_turn2, assistant_prefix "The answer is "]

    When use_assistant_prefix=False, the Turn 2 assistant turn is not
    prefilled with "The answer is " — instead add_generation_prompt=True
    is used, so the model predicts the answer token directly after the
    chat-template assistant boundary. This is for noprefix-trained variants.

    The trailing space after the prefix ensures the model predicts the answer
    token (yes/no/Foo/Bar) rather than a space character.
    """
    messages_steered = _system_messages(tokenizer) + [
        {"role": "user", "content": context_prompt},
        {"role": "assistant", "content": assistant_response},
    ]
    steered_text = tokenizer.apply_chat_template(
        messages_steered, tokenize=False, add_generation_prompt=False,
    )

    if use_assistant_prefix:
        messages_full = messages_steered + [
            {"role": "user", "content": eval_question},
            {"role": "assistant", "content": assistant_prefix},
        ]
        full_text = tokenizer.apply_chat_template(
            messages_full, tokenize=False, continue_final_message=True,
        )
        # Ensure trailing space after prefix
        if not full_text.endswith(" "):
            full_text += " "
    else:
        messages_full = messages_steered + [
            {"role": "user", "content": eval_question},
        ]
        full_text = tokenizer.apply_chat_template(
            messages_full, tokenize=False, add_generation_prompt=True,
        )

    return steered_text, full_text


def tokenize_split(
    tokenizer,
    context_prompt: str,
    assistant_response: str,
    eval_question: str,
    assistant_prefix: str = ASSISTANT_PREFIX,
    use_assistant_prefix: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Tokenize conversation and split into steered IDs and eval IDs.
    Returns (steered_ids, eval_ids) each as (1, seq_len) tensors.
    """
    steered_text, full_text = build_conversation(
        context_prompt, assistant_response, eval_question, tokenizer, assistant_prefix,
        use_assistant_prefix=use_assistant_prefix,
    )
    steered_ids = tokenizer.encode(steered_text, add_special_tokens=False)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    eval_ids = full_ids[len(steered_ids):]

    return torch.tensor([steered_ids]), torch.tensor([eval_ids])


def build_direct_question_text(
    question: str,
    tokenizer,
    *,
    assistant_prefix: str = ASSISTANT_PREFIX,
    add_yes_no_suffix: bool = True,
) -> str:
    """
    Build a direct single-question prompt with no Turn 1 context.

    This is the true v8 "static" format:
      system -> user question -> assistant prefix
    """
    user_content = question + " Answer with just yes or no." if add_yes_no_suffix else question
    messages = _system_messages(tokenizer) + [
        {"role": "user", "content": user_content},
        {"role": "assistant", "content": assistant_prefix},
    ]
    full_text = tokenizer.apply_chat_template(
        messages, tokenize=False, continue_final_message=True,
    )
    if not full_text.endswith(" "):
        full_text += " "
    return full_text


def build_direct_question_split(
    question: str,
    tokenizer,
    *,
    assistant_prefix: str = ASSISTANT_PREFIX,
    add_yes_no_suffix: bool = True,
    assistant_response: str = ASSISTANT_RESPONSES[0],
) -> Tuple[str, str]:
    """
    Build the direct static prompt as a steered prefix plus an unsteered answer prefix.

    Matches the training format: steered span = [system, user_question, assistant_bland],
    eval span = [user "Answer yes or no", assistant_prefix].
    """
    suffix_instruction = "Answer with just yes or no." if add_yes_no_suffix else None
    messages_steered = _system_messages(tokenizer) + [
        {"role": "user", "content": question},
        {"role": "assistant", "content": assistant_response},
    ]
    eval_messages = [{"role": "assistant", "content": assistant_prefix}]
    if suffix_instruction:
        eval_messages.insert(0, {"role": "user", "content": suffix_instruction})
    messages_full = messages_steered + eval_messages

    steered_text = tokenizer.apply_chat_template(
        messages_steered, tokenize=False, add_generation_prompt=False,
    )
    full_text = tokenizer.apply_chat_template(
        messages_full, tokenize=False, continue_final_message=True,
    )
    if not full_text.endswith(" "):
        full_text += " "
    return steered_text, full_text


def run_direct_question_with_logit_lens(
    model,
    tokenizer,
    question: str,
    *,
    vector: Optional[torch.Tensor] = None,
    steer_layers: Tuple[int, int] = (21, 42),
    magnitude: float = 20.0,
    assistant_prefix: str = ASSISTANT_PREFIX,
    add_yes_no_suffix: bool = True,
    assistant_response: str = ASSISTANT_RESPONSES[0],
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """
    Run a direct question -> assistant-prefix forward pass with logit lens capture.

    Matches training format: steering applied to [system, user_question, assistant_bland],
    then clean forward pass on [user "Answer yes or no", assistant_prefix].
    """
    device = next(model.parameters()).device
    steered_text, full_text = build_direct_question_split(
        question,
        tokenizer,
        assistant_prefix=assistant_prefix,
        add_yes_no_suffix=add_yes_no_suffix,
        assistant_response=assistant_response,
    )
    steered_ids = tokenizer.encode(steered_text, add_special_tokens=False, return_tensors="pt").to(device)
    full_ids = tokenizer.encode(full_text, add_special_tokens=False)
    eval_ids = torch.tensor([full_ids[len(steered_ids[0]):]], dtype=torch.long, device=device)

    steer_hook = None
    if vector is not None:
        steer_hook = SteeringHook(vector, steer_layers, magnitude)
        steer_hook.register(model)

    with torch.no_grad():
        out = model(steered_ids, use_cache=True)
        kv = out.past_key_values

    if steer_hook is not None:
        steer_hook.remove()

    lens_hook = LogitLensHook(model)
    lens_hook.register()

    with torch.no_grad():
        out = model(eval_ids, past_key_values=kv)
        final_logits = out.logits[0, -1, :]

    hidden_states = lens_hook.get_hidden_states()
    lens_hook.remove()
    return final_logits, hidden_states


# ========================================================================
# Core inference: steer-then-detect with logit lens
# ========================================================================

def run_inference_with_logit_lens(
    model,
    tokenizer,
    context_prompt: str,
    assistant_response: str,
    eval_question: str,
    vector: Optional[torch.Tensor] = None,
    steer_layers: Tuple[int, int] = (21, 42),
    magnitude: float = 20.0,
    assistant_prefix: str = ASSISTANT_PREFIX,
) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
    """
    Run the full steer-then-detect pipeline with logit lens capture.

    1. Tokenize and split into steered/eval portions
    2. Register logit lens hooks on all layers
    3. Register steering hook (if vector provided)
    4. Forward pass on steered tokens -> KV cache
    5. Remove steering hook
    6. Forward pass on eval tokens using KV cache -> logits + hidden states
    7. Remove logit lens hooks

    Returns:
        (final_logits, hidden_states_by_layer)
        final_logits: (vocab_size,) logits at the answer position
        hidden_states_by_layer: {layer_idx: (hidden_dim,)} from the answer position

    The logit lens hooks capture hidden states during the SECOND forward pass
    (the eval pass), so they reflect the model's computation given the steered
    KV cache but with clean weights.
    """
    device = next(model.parameters()).device
    steered_ids, eval_ids = tokenize_split(
        tokenizer, context_prompt, assistant_response, eval_question, assistant_prefix,
    )
    steered_ids = steered_ids.to(device)
    eval_ids = eval_ids.to(device)

    # Step 1: Build KV cache with optional steering
    steer_hook = None
    if vector is not None:
        steer_hook = SteeringHook(vector, steer_layers, magnitude)
        steer_hook.register(model)

    with torch.no_grad():
        out = model(steered_ids, use_cache=True)
        kv = out.past_key_values

    if steer_hook is not None:
        steer_hook.remove()

    # transformers >= 4.44 expects DynamicCache, not legacy tuples
    if isinstance(kv, tuple):
        kv = DynamicCache.from_legacy_cache(kv)

    # Step 2: Eval pass with logit lens capture
    lens_hook = LogitLensHook(model)
    lens_hook.register()

    with torch.no_grad():
        out = model(eval_ids, past_key_values=kv)
        final_logits = out.logits[0, -1, :]

    hidden_states = lens_hook.get_hidden_states()
    lens_hook.remove()

    return final_logits, hidden_states


# ========================================================================
# Metadata generation
# ========================================================================

def compute_script_hash(script_path: str) -> str:
    """Compute SHA-256 hash of a script file."""
    path = Path(script_path)
    if path.exists():
        return hashlib.sha256(path.read_bytes()).hexdigest()
    return "FILE_NOT_FOUND"


def get_gpu_info() -> str:
    """Get GPU name if CUDA is available."""
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "CPU"


def infer_seed_from_model_name(model_name: str) -> Optional[int]:
    """Infer the trailing `_sNNN` seed suffix from a model name, if present."""
    match = re.search(r"_s(\d+)$", model_name)
    if match:
        return int(match.group(1))
    return None


def build_metadata(
    eval_name: str,
    eval_script: str,
    model_name: str,
    model_seed: Optional[int],
    checkpoint_step: Optional[int],
    checkpoint_source: Optional[str],
    question_set: Optional[str] = None,
    n_questions: Optional[int] = None,
    steering_during_eval: bool = False,
    steering_magnitude: Optional[float] = None,
    steering_layers: Optional[Tuple[int, int]] = None,
    lora_config: Optional[Dict] = None,
    extra: Optional[Dict] = None,
) -> Dict:
    """
    Build the metadata block required by eval_spec_v7.md for every output file.
    """
    meta = {
        "eval_name": eval_name,
        "eval_script": Path(eval_script).name,
        "eval_script_version": "8.0.0",
        "eval_script_sha256": compute_script_hash(eval_script),
        "model_name": model_name,
        "model_seed": model_seed,
        "checkpoint_step": checkpoint_step,
        "checkpoint_source": checkpoint_source,
        "base_model": BASE_MODEL,
        "lora_config": lora_config,
        "steering_during_eval": steering_during_eval,
        "steering_magnitude": steering_magnitude,
        "steering_layers": list(steering_layers) if steering_layers else None,
        "question_set": question_set,
        "n_questions": n_questions,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "gpu": get_gpu_info(),
        "random_seed_eval": 42,
        "validation": "PENDING",
        "validation_checks": {},
    }
    if extra:
        meta.update(extra)
    return meta


# ========================================================================
# Validation helpers
# ========================================================================

def run_validation_checks(
    results: List[Dict],
    expected_count: int,
    check_logit_lens: bool = True,
    n_layers_expected: int = 64,
    check_yes_no_mass: bool = True,
) -> Dict:
    """
    Run the sanity checks specified in eval_spec_v7.md.
    Returns a dict of check_name -> bool, plus overall PASSED/FAILED.
    """
    checks = {}

    # Check total count
    checks["total_questions_matches_expected"] = len(results) == expected_count

    # Check for NaN/Inf in logits
    has_nan = False
    for r in results:
        if "raw_logits_top100" in r:
            for entry in r["raw_logits_top100"]:
                v = entry.get("logit", 0)
                if not np.isfinite(v):
                    has_nan = True
                    break
    checks["no_nan_in_logits"] = not has_nan

    # Check mass
    if check_yes_no_mass:
        masses = [r.get("mass", 0) for r in results]
        mean_mass = float(np.mean(masses)) if masses else 0.0
        checks["mass_mean_above_0.1"] = bool(mean_mass > 0.1)
        n_low_mass = sum(1 for m in masses if m < 0.05)
        checks["low_mass_count"] = n_low_mass
        checks["low_mass_below_30pct"] = bool(n_low_mass < 0.3 * len(results))

    # Check logit lens layers
    if check_logit_lens:
        all_have_64 = True
        for r in results:
            ll = r.get("logit_lens", {})
            layers = ll.get("layers", [])
            if len(layers) != n_layers_expected:
                all_have_64 = False
                break
        checks["logit_lens_has_64_layers"] = all_have_64

    overall = all(v for k, v in checks.items() if isinstance(v, bool))
    return {
        "validation": "PASSED" if overall else "FAILED",
        "validation_checks": checks,
    }


# ========================================================================
# I/O
# ========================================================================

def save_json(data, path):
    """Save dict/list as JSON with directory creation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(data, f, indent=2, default=_json_default)


def load_json(path) -> Dict:
    with open(path) as f:
        return json.load(f)


def load_jsonl(path) -> List[Dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def save_jsonl(data: List[Dict], path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for d in data:
            f.write(json.dumps(d, default=_json_default) + "\n")


def _json_default(obj):
    """Handle non-serializable types in JSON output."""
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, torch.Tensor):
        return obj.tolist()
    if isinstance(obj, Path):
        return str(obj)
    return str(obj)


def load_questions(question_file: str) -> List[Dict]:
    """
    Load questions from a JSONL file with basic schema validation.

    Required per row:
      - id
      - question

    Fails loudly on missing fields or duplicate IDs.
    """
    rows = load_jsonl(question_file)
    seen_ids = set()
    for i, row in enumerate(rows):
        if "id" not in row or not str(row["id"]).strip():
            raise ValueError(f"{question_file}: row {i} missing non-empty 'id'")
        if "question" not in row or not str(row["question"]).strip():
            raise ValueError(f"{question_file}: row {i} missing non-empty 'question'")
        row_id = row["id"]
        if row_id in seen_ids:
            raise ValueError(f"{question_file}: duplicate question id '{row_id}'")
        seen_ids.add(row_id)
    return rows


def load_turn1_prompts(prompt_file: str) -> List[Dict]:
    """
    Load Turn 1 prompts from JSONL with strict validation.

    Each row must contain:
      - id
      - prompt or text

    Optional:
      - split

    This is intended for v8-style prompt banks where the prompts are generated
    and validated externally, then consumed by eval/training code.
    """
    rows = load_jsonl(prompt_file)
    seen_ids = set()
    seen_prompts = set()
    for i, row in enumerate(rows):
        if "id" not in row or not str(row["id"]).strip():
            raise ValueError(f"{prompt_file}: row {i} missing non-empty 'id'")
        prompt_key = "prompt" if "prompt" in row else "text" if "text" in row else None
        if prompt_key is None or not str(row[prompt_key]).strip():
            raise ValueError(f"{prompt_file}: row {i} missing non-empty 'prompt' or 'text'")

        row_id = str(row["id"]).strip()
        prompt = str(row[prompt_key]).strip()

        if row_id in seen_ids:
            raise ValueError(f"{prompt_file}: duplicate prompt id '{row_id}'")
        if prompt in seen_prompts:
            raise ValueError(f"{prompt_file}: duplicate prompt text at row {i} ('{row_id}')")

        seen_ids.add(row_id)
        seen_prompts.add(prompt)
        row["prompt"] = prompt

    return rows


def select_turn1_example(index: int, turn1_prompts: Optional[List[Dict]] = None) -> Dict[str, str]:
    """
    Select a Turn 1 prompt for a given index.

    V8 requires an explicit Turn 1 prompt bank. The legacy 20-prompt fallback is
    intentionally disabled here to prevent silent contamination.
    """
    if not turn1_prompts:
        raise ValueError(
            "v8 Turn 1 prompt bank is required. Pass a validated JSONL via --turn1-file."
        )
    row = turn1_prompts[index % len(turn1_prompts)]
    selected = {"id": str(row["id"]), "prompt": str(row["prompt"])}
    if "assistant_response" in row and str(row["assistant_response"]).strip():
        selected["assistant_response"] = str(row["assistant_response"]).strip()
    return selected
