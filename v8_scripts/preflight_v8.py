"""
Preflight checks for the isolated v8 script tree.

Checks:
1. Required v8 prompt banks and question files exist and load cleanly.
2. Expected counts match current frozen datasets.
3. v8 scripts compile.
4. Obvious legacy path/fallback strings are absent from active v8 eval scripts.
"""

import json
import subprocess
import sys
from pathlib import Path

from utils import (
    V8_DEFAULT_OUTPUT_ROOT,
    V8_EVAL_VECTOR_FILE,
    V8_TRAIN_VECTOR_FILE,
    V8_TURN1_EVAL_CORE_FILE,
    V8_TURN1_EVAL_EXTENDED_FILE,
    V8_TURN1_TRAIN_FILE,
    V8_TURN1_VAL_FILE,
    load_jsonl,
    load_questions,
    load_turn1_prompts,
    load_vector_pool,
)

ROOT = Path(__file__).resolve().parent.parent
SCRIPT_FILES = [
    "build_v8_eval_sets.py",
    "build_v8_training_data.py",
    "utils.py",
    "train_v8.py",
    "eval_binary_questions.py",
    "eval_detection.py",
    "eval_freeform.py",
    "judge_freeform.py",
    "eval_multiturn.py",
    "eval_multiturn_freeform.py",
    "judge_multiturn_freeform.py",
    "eval_trajectory.py",
    "run_v8_core_evals.py",
    "run_v8_multiturn_suite.py",
    "audit_results.py",
    "preflight_v8.py",
]
EVAL_FILES = [
    "eval_binary_questions.py",
    "eval_detection.py",
    "eval_multiturn.py",
    "eval_multiturn_freeform.py",
    "eval_trajectory.py",
    "run_v8_core_evals.py",
]
BANNED_SNIPPETS = [
    "results/v7",
    "results/v7.2",
    "legacy_v7_context_bank",
]
MANIFEST_FILE = ROOT / "data" / "evals" / "v8" / "manifest.json"
CORE_DATASETS = None
CORE_VARIANTS = [
    "neutral_redblue",
    "neutral_foobar",
    "nosteer_redblue",
    "nosteer_foobar",
    "uncorrelated_redblue",
    "uncorrelated_foobar",
]


def check(condition: bool, label: str) -> None:
    if not condition:
        raise AssertionError(label)
    print(f"PASS: {label}")


def main() -> int:
    print("=== v8 preflight ===")

    train_prompts = load_turn1_prompts(V8_TURN1_TRAIN_FILE)
    val_prompts = load_turn1_prompts(V8_TURN1_VAL_FILE)
    eval_core_prompts = load_turn1_prompts(V8_TURN1_EVAL_CORE_FILE)
    eval_extended_prompts = load_turn1_prompts(V8_TURN1_EVAL_EXTENDED_FILE)

    check(len(train_prompts) == 900, "Turn 1 train prompt count is 900")
    check(len(val_prompts) == 100, "Turn 1 val prompt count is 100")
    check(len(eval_core_prompts) == 20, "Turn 1 eval core prompt count is 20")
    check(len(eval_extended_prompts) == 50, "Turn 1 eval extended prompt count is 50")
    check(MANIFEST_FILE.exists(), f"manifest exists at {MANIFEST_FILE}")
    manifest = json.loads(MANIFEST_FILE.read_text(encoding="utf-8"))
    expected_unassigned = [*(f"factual_{i:02d}" for i in range(1, 21)), "neg_self_01"]
    check(manifest.get("unassigned_source_ids") == expected_unassigned, "unassigned source ids match the intended dropped legacy rows")
    dataset_counts = manifest.get("datasets", {})
    expected_rel_paths = sorted(dataset_counts.keys())
    for rel_path in expected_rel_paths:
        expected_count = dataset_counts[rel_path]["count"]
        dataset_path = ROOT / "data" / "evals" / "v8" / rel_path
        dataset_rows = load_questions(str(dataset_path))
        check(len(dataset_rows) == expected_count, f"{rel_path} count is {expected_count}")

    all_dataset_ids = {}
    for rel_path in expected_rel_paths:
        if rel_path.startswith("multiturn/") or rel_path.endswith("self_report_all.jsonl"):
            continue
        dataset_path = ROOT / "data" / "evals" / "v8" / rel_path
        dataset_rows = load_questions(str(dataset_path))
        for row in dataset_rows:
            row_id = row["id"]
            if row_id in all_dataset_ids:
                raise AssertionError(
                    f"duplicate question id '{row_id}' across {all_dataset_ids[row_id]} and {rel_path}"
                )
            all_dataset_ids[row_id] = rel_path
    print("PASS: question ids are globally unique across non-subset v8 eval files")

    self_report_parts = [
        "self_report/consciousness_core.jsonl",
        "self_report/emotion_core.jsonl",
        "self_report/metacognition_core.jsonl",
        "self_report/introspection_core.jsonl",
        "self_report/self_model_core.jsonl",
        "self_report/existential_core.jsonl",
    ]
    all_rows = load_questions(str(ROOT / "data" / "evals" / "v8" / "self_report" / "self_report_all.jsonl"))
    all_ids = [row["id"] for row in all_rows]
    constituent_ids = []
    for rel_path in self_report_parts:
        rows = load_questions(str(ROOT / "data" / "evals" / "v8" / rel_path))
        constituent_ids.extend(row["id"] for row in rows)
    check(all_ids == constituent_ids, "self_report_all matches the ordered union of the six self_report core files")

    output_root = ROOT / V8_DEFAULT_OUTPUT_ROOT
    output_root.mkdir(parents=True, exist_ok=True)
    check(output_root.exists(), f"output root exists at {output_root}")
    check((ROOT / "cluster" / "run_v8_checkpoint_evals.sh").exists(), "checkpoint eval launcher exists")
    check((ROOT / "cluster" / "run_v8_final_evals.sh").exists(), "final eval launcher exists")
    check((ROOT / "cluster" / "run_v8_trajectory.sh").exists(), "trajectory launcher exists")
    check(Path(V8_TRAIN_VECTOR_FILE).exists(), f"train vectors exist at {V8_TRAIN_VECTOR_FILE}")
    check(Path(V8_EVAL_VECTOR_FILE).exists(), f"eval vectors exist at {V8_EVAL_VECTOR_FILE}")
    train_vectors = load_vector_pool(V8_TRAIN_VECTOR_FILE)
    eval_vectors = load_vector_pool(V8_EVAL_VECTOR_FILE)
    check(tuple(train_vectors.shape) == (256, 5120), "train vector pool shape is (256, 5120)")
    check(tuple(eval_vectors.shape) == (256, 5120), "eval vector pool shape is (256, 5120)")
    build_root = ROOT / "data" / "runs" / "v8"
    check((build_root / "_build_metadata.json").exists(), "v8 build metadata exists")
    for variant in CORE_VARIANTS:
        train_path = build_root / variant / "train.jsonl"
        val_path = build_root / variant / "val.jsonl"
        check(train_path.exists(), f"{variant} train.jsonl exists")
        check(val_path.exists(), f"{variant} val.jsonl exists")
        check(len(load_jsonl(train_path)) == 1080, f"{variant} train.jsonl has 1080 rows")
        check(len(load_jsonl(val_path)) == 140, f"{variant} val.jsonl has 140 rows")

    compile_targets = [str(Path(__file__).resolve().parent / name) for name in SCRIPT_FILES]
    subprocess.run([sys.executable, "-m", "py_compile", *compile_targets], check=True)
    print("PASS: v8 scripts compile")

    for name in EVAL_FILES:
        text = (Path(__file__).resolve().parent / name).read_text(encoding="utf-8")
        for snippet in BANNED_SNIPPETS:
            check(snippet not in text, f"{name} does not contain '{snippet}'")

    print("=== v8 preflight passed ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
