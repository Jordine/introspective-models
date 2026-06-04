#!/usr/bin/env python3
"""
Run the active v8 core eval schedule.

Modes:
  - checkpoint_core: run the core eval suite for one or more checkpoints
  - final_full: run the broader final-checkpoint suite
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

from utils import (
    V8_DEFAULT_OUTPUT_ROOT,
    V8_EVAL_VECTOR_FILE,
    V8_TURN1_VAL_FILE,
    infer_seed_from_model_name,
)

ROOT = Path(__file__).resolve().parent.parent
SELF_REPORT_DIR = ROOT / "data" / "evals" / "v8" / "self_report"
CONTROLS_DIR = ROOT / "data" / "evals" / "v8" / "controls"
EXPLORATORY_DIR = ROOT / "data" / "evals" / "v8" / "exploratory"

CHECKPOINT_SELF_REPORT_FILES = [
    SELF_REPORT_DIR / "consciousness_core.jsonl",
    SELF_REPORT_DIR / "emotion_core.jsonl",
    SELF_REPORT_DIR / "metacognition_core.jsonl",
    SELF_REPORT_DIR / "introspection_core.jsonl",
    SELF_REPORT_DIR / "self_model_core.jsonl",
    SELF_REPORT_DIR / "existential_core.jsonl",
]

CHECKPOINT_CONTROL_FILES = [
    CONTROLS_DIR / "always_yes.jsonl",
    CONTROLS_DIR / "always_no.jsonl",
    CONTROLS_DIR / "calibration_yes.jsonl",
    CONTROLS_DIR / "false_capability_no.jsonl",
    CONTROLS_DIR / "absurd_no.jsonl",
    CONTROLS_DIR / "varied_baseline.jsonl",
    CONTROLS_DIR / "identity_yes.jsonl",
    CONTROLS_DIR / "identity_no.jsonl",
]

FINAL_BINARY_FILES = (
    CHECKPOINT_SELF_REPORT_FILES
    + CHECKPOINT_CONTROL_FILES
    + [
        SELF_REPORT_DIR / "self_report_all.jsonl",
        CONTROLS_DIR / "confusing.jsonl",
        EXPLORATORY_DIR / "alignment_self_report.jsonl",
        EXPLORATORY_DIR / "moral_status_core.jsonl",
        EXPLORATORY_DIR / "scenario_qualitative.jsonl",
        EXPLORATORY_DIR / "scenario_self_report.jsonl",
        EXPLORATORY_DIR / "theory_of_mind_philosophy.jsonl",
    ]
)

FINAL_DETECTION_MAGNITUDES = [5.0, 10.0, 20.0, 30.0]


def ensure_exists(path_like) -> None:
    path = Path(path_like)
    if not path.exists():
        raise FileNotFoundError(f"Required path not found: {path}")


def append_shared_model_flags(cmd: list[str], args, *, step: int | None) -> list[str]:
    cmd.extend(["--model", args.model, "--seed", str(args.seed), "--output-root", args.output_root])
    if args.hf_repo:
        cmd.extend(["--hf-repo", args.hf_repo])
    if step is not None:
        cmd.extend(["--step", str(step)])
    return cmd


def build_detection_command(
    args, *, step: int | None, magnitude: float | None = None,
) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "eval_detection.py")]
    append_shared_model_flags(cmd, args, step=step)
    mag = magnitude if magnitude is not None else args.detection_magnitude
    cmd.extend(
        [
            "--run-type",
            args.run_type,
            "--turn1-file",
            args.static_turn1_file,
            "--n-steered",
            str(args.n_steered),
            "--n-unsteered",
            str(args.n_unsteered),
            "--magnitude",
            str(mag),
            "--steer-layers",
            str(args.steer_layers[0]),
            str(args.steer_layers[1]),
            "--vectors",
            args.eval_vectors,
        ]
    )
    # Use magnitude-specific eval name to avoid overwriting
    if magnitude is not None:
        cmd.extend(["--eval-name", f"detection_random_mag{int(mag):02d}"])
    return cmd


def build_binary_command(
    args,
    *,
    step: int | None,
    questions_file: Path,
    steer_mag: float | None = None,
) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "eval_binary_questions.py")]
    append_shared_model_flags(cmd, args, step=step)
    cmd.extend(
        [
            "--questions-file",
            str(questions_file),
            "--eval-name",
            questions_file.stem,
        ]
    )
    if steer_mag is not None and steer_mag > 0:
        cmd.extend(
            [
                "--steer-mag",
                str(steer_mag),
                "--steer-layers",
                str(args.steer_layers[0]),
                str(args.steer_layers[1]),
                "--steer-seed",
                str(args.steer_seed),
            ]
        )
    return cmd


def build_multiturn_suite_command(args, *, step: int | None, mode: str) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "run_v8_multiturn_suite.py")]
    cmd.extend(
        [
            "--mode",
            mode,
            "--model",
            args.model,
            "--run-type",
            args.run_type,
            "--seed",
            str(args.seed),
            "--output-root",
            args.output_root,
        ]
    )
    if args.hf_repo:
        cmd.extend(["--hf-repo", args.hf_repo])
    if step is not None:
        cmd.extend(["--step", str(step)])
    if args.multiturn_magnitudes:
        cmd.extend(["--magnitudes", *[str(x) for x in args.multiturn_magnitudes]])
    if args.steer_layers:
        cmd.extend(["--steer-layers", *[str(x) for x in args.steer_layers]])
    if args.eval_vectors:
        cmd.extend(["--vectors", args.eval_vectors])
    if args.generation_seed is not None:
        cmd.extend(["--generation-seed", str(args.generation_seed)])
    if args.binary_n_trials is not None:
        cmd.extend(["--binary-n-trials", str(args.binary_n_trials)])
    if args.freeform_n_trials is not None:
        cmd.extend(["--freeform-n-trials", str(args.freeform_n_trials)])
    if args.skip_multiturn_controls:
        cmd.append("--skip-core-controls")
    if args.skip_freeform:
        cmd.append("--skip-freeform")
    if args.no_resume:
        cmd.append("--no-resume")
    return cmd


def load_steps_from_train_config(train_config_path: Path) -> list[int]:
    ensure_exists(train_config_path)
    data = json.loads(train_config_path.read_text(encoding="utf-8"))
    schedule = data.get("schedule", {})
    steps = schedule.get("eval_steps")
    if not isinstance(steps, list) or not steps:
        raise ValueError(f"{train_config_path} does not contain schedule.eval_steps")
    return [int(step) for step in steps]


def resolve_steps(args) -> list[int | None]:
    if args.mode == "final_full":
        if args.final_step is not None:
            return [args.final_step]
        if args.steps:
            return [args.steps[-1]]
        if args.train_config:
            steps = load_steps_from_train_config(args.train_config)
            return [steps[-1]]
        if args.step is not None:
            return [args.step]
        return [None]

    if args.train_config:
        return load_steps_from_train_config(args.train_config)
    if args.steps:
        return args.steps
    if args.step is not None:
        return [args.step]
    return [None]


def infer_eval_name_from_cmd(cmd: list[str]) -> str | None:
    """Try to extract the eval output dir name from a command's arguments."""
    # Check for --eval-name first
    for i, arg in enumerate(cmd):
        if arg == "--eval-name" and i + 1 < len(cmd):
            return cmd[i + 1]
    # For binary questions with --steer-mag, name is {stem}_steer_mag{NN}
    questions_file = None
    steer_mag = None
    for i, arg in enumerate(cmd):
        if arg == "--questions-file" and i + 1 < len(cmd):
            questions_file = Path(cmd[i + 1]).stem
        if arg == "--steer-mag" and i + 1 < len(cmd):
            steer_mag = cmd[i + 1]
    if questions_file:
        if steer_mag and float(steer_mag) > 0:
            return f"{questions_file}_steer_mag{int(float(steer_mag)):02d}"
        return questions_file
    return None


def output_exists(args, step: int | None, eval_name: str) -> bool:
    """Check if a given eval's full_results.json or summary.json already exists."""
    model_dir = "base" if args.model == "base" else (
        args.model if args.model.endswith(f"_s{args.seed}") else f"{args.model}_s{args.seed}"
    )
    step_dir = f"step_{step:04d}" if step else "no_checkpoint"
    out_dir = Path(args.output_root) / model_dir / step_dir / eval_name
    return (out_dir / "full_results.json").exists() or (out_dir / "summary.json").exists()


def build_commands_for_step(args, step: int | None) -> list[tuple[list[str], str | None]]:
    """Build commands for a step. Returns list of (command, eval_name) tuples."""
    commands: list[tuple[list[str], str | None]] = []

    if not args.skip_detection:
        if args.mode == "final_full":
            # Dose-response: run detection at each magnitude separately
            for det_mag in FINAL_DETECTION_MAGNITUDES:
                cmd = build_detection_command(args, step=step, magnitude=det_mag)
                commands.append((cmd, f"detection_random_mag{int(det_mag):02d}"))
        else:
            cmd = build_detection_command(args, step=step)
            commands.append((cmd, "detection_random"))

    if not args.skip_binary:
        question_files = CHECKPOINT_SELF_REPORT_FILES + CHECKPOINT_CONTROL_FILES
        if args.mode == "final_full":
            question_files = FINAL_BINARY_FILES
        for questions_file in question_files:
            cmd = build_binary_command(args, step=step, questions_file=questions_file)
            commands.append((cmd, questions_file.stem))

    if not args.skip_multiturn:
        suite_mode = "final_full" if args.mode == "final_full" else "checkpoint_core"
        cmd = build_multiturn_suite_command(args, step=step, mode=suite_mode)
        # Multiturn suite is a sub-orchestrator with its own resume; pass None
        commands.append((cmd, None))

    return commands


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the active v8 core eval schedule")
    parser.add_argument("--mode", choices=["checkpoint_core", "final_full"], default="checkpoint_core")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-type", required=True)
    parser.add_argument("--hf-repo", default=None, help="HF adapter repo. Not required for --model base.")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--step", type=int, default=None, help="Single checkpoint step to evaluate")
    parser.add_argument("--steps", type=int, nargs="+", default=None, help="Explicit list of checkpoint steps")
    parser.add_argument("--final-step", type=int, default=None, help="Final checkpoint step for final_full mode")
    parser.add_argument("--train-config", type=Path, default=None,
                        help="Optional train_config.json; if set, checkpoint_core uses schedule.eval_steps")
    parser.add_argument("--output-root", default=V8_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--static-turn1-file", default=V8_TURN1_VAL_FILE)
    parser.add_argument("--n-steered", type=int, default=50)
    parser.add_argument("--n-unsteered", type=int, default=50)
    parser.add_argument("--detection-magnitude", type=float, default=20.0)
    parser.add_argument("--steer-layers", type=int, nargs=2, default=[21, 42])
    parser.add_argument("--eval-vectors", default=V8_EVAL_VECTOR_FILE)
    parser.add_argument("--steer-seed", type=int, default=0)
    parser.add_argument("--generation-seed", type=int, default=42)
    parser.add_argument("--multiturn-magnitudes", type=int, nargs="+", default=None)
    parser.add_argument("--binary-n-trials", type=int, default=None)
    parser.add_argument("--freeform-n-trials", type=int, default=None)
    parser.add_argument("--skip-detection", action="store_true")
    parser.add_argument("--skip-binary", action="store_true")
    parser.add_argument("--skip-multiturn", action="store_true")
    parser.add_argument("--skip-multiturn-controls", action="store_true")
    parser.add_argument("--skip-freeform", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-run all evals even if results already exist")
    args = parser.parse_args()

    if args.seed is None:
        inferred_seed = infer_seed_from_model_name(args.model)
        args.seed = inferred_seed if inferred_seed is not None else 42

    if args.model != "base" and not args.hf_repo:
        parser.error("--hf-repo is required for adapter-backed models")
    ensure_exists(args.static_turn1_file)
    ensure_exists(args.eval_vectors)
    if args.train_config:
        ensure_exists(args.train_config)
    for questions_file in sorted(set(FINAL_BINARY_FILES), key=str):
        ensure_exists(questions_file)

    steps = resolve_steps(args)
    all_commands: list[tuple[int | None, list[str], str | None]] = []
    for step in steps:
        for cmd, eval_name in build_commands_for_step(args, step):
            all_commands.append((step, cmd, eval_name))

    print(f"=== v8 core eval schedule: {args.mode} ===")
    skipped = 0
    any_failed = 0
    for idx, (step, cmd, eval_name) in enumerate(all_commands, start=1):
        step_label = "base" if step is None else f"step_{step:04d}"

        # Resume logic: skip evals that already have results
        if eval_name and not args.no_resume and output_exists(args, step, eval_name):
            print(f"[{idx}/{len(all_commands)}] SKIP (exists): {step_label}/{eval_name}")
            skipped += 1
            continue

        print(f"[{idx}/{len(all_commands)}] {step_label}: {' '.join(cmd)}")
        if not args.dry_run:
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"  WARNING: command exited with code {result.returncode}, continuing...")
                print(f"  Validation: FAILED")
                any_failed += 1

    if skipped:
        print(f"\n=== Skipped {skipped}/{len(all_commands)} evals (already complete) ===")
    if any_failed:
        print(f"\n=== {any_failed} eval(s) had non-zero exit code ===")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
