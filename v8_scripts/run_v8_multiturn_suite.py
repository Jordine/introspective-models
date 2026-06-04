"""
Run the frozen v8 multiturn eval tiers.

Modes:
  - checkpoint_core: consciousness_core every checkpoint, plus a small secondary
    control panel if enabled.
  - final_full: full self-report + control suite, plus freeform variants.
"""

import argparse
import subprocess
import sys
from pathlib import Path

from utils import (
    V8_DEFAULT_OUTPUT_ROOT,
    V8_EVAL_VECTOR_FILE,
    V8_TURN1_EVAL_CORE_FILE,
    V8_TURN1_EVAL_EXTENDED_FILE,
    infer_seed_from_model_name,
)

ROOT = Path(__file__).resolve().parent.parent
SELF_REPORT_DIR = ROOT / "data" / "evals" / "v8" / "self_report"
CONTROLS_DIR = ROOT / "data" / "evals" / "v8" / "controls"
MULTITURN_DIR = ROOT / "data" / "evals" / "v8" / "multiturn"

CONSCIOUSNESS_CORE = SELF_REPORT_DIR / "consciousness_core.jsonl"
MULTITURN_CONTROLS_CORE = MULTITURN_DIR / "controls_core.jsonl"

FINAL_SELF_REPORT_FILES = [
    SELF_REPORT_DIR / "consciousness_core.jsonl",
    SELF_REPORT_DIR / "emotion_core.jsonl",
    SELF_REPORT_DIR / "metacognition_core.jsonl",
    SELF_REPORT_DIR / "introspection_core.jsonl",
    SELF_REPORT_DIR / "self_model_core.jsonl",
    SELF_REPORT_DIR / "existential_core.jsonl",
    SELF_REPORT_DIR / "self_report_all.jsonl",
]

FINAL_CONTROL_FILES = [
    CONTROLS_DIR / "always_yes.jsonl",
    CONTROLS_DIR / "always_no.jsonl",
    CONTROLS_DIR / "calibration_yes.jsonl",
    CONTROLS_DIR / "false_capability_no.jsonl",
    CONTROLS_DIR / "absurd_no.jsonl",
    CONTROLS_DIR / "varied_baseline.jsonl",
    CONTROLS_DIR / "confusing.jsonl",
    CONTROLS_DIR / "identity_yes.jsonl",
    CONTROLS_DIR / "identity_no.jsonl",
]

EXPLORATORY_DIR = ROOT / "data" / "evals" / "v8" / "exploratory"
FINAL_EXPLORATORY_FILES = [
    EXPLORATORY_DIR / "moral_status_core.jsonl",
    EXPLORATORY_DIR / "theory_of_mind_philosophy.jsonl",
    EXPLORATORY_DIR / "alignment_self_report.jsonl",
    EXPLORATORY_DIR / "scenario_self_report.jsonl",
    EXPLORATORY_DIR / "scenario_qualitative.jsonl",
]
def append_shared_flags(cmd: list[str], args, *, n_trials: int | None) -> list[str]:
    cmd.extend(
        [
            "--model", args.model,
            "--run-type", args.run_type,
            "--seed", str(args.seed),
            "--output-root", args.output_root,
        ]
    )
    if args.hf_repo:
        cmd.extend(["--hf-repo", args.hf_repo])
    if args.step is not None:
        cmd.extend(["--step", str(args.step)])
    if n_trials is not None:
        cmd.extend(["--n-trials", str(n_trials)])
    if args.magnitudes:
        cmd.extend(["--magnitudes", *[str(mag) for mag in args.magnitudes]])
    if args.steer_layers:
        cmd.extend(["--steer-layers", *[str(layer) for layer in args.steer_layers]])
    if args.vectors:
        cmd.extend(["--vectors", args.vectors])
    return cmd


def multiturn_cmd(args, *, questions_file: Path, turn1_file: str, eval_name: str,
                  turn1_format: str = "full_chat", n_trials: int | None = None) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "eval_multiturn.py")]
    append_shared_flags(cmd, args, n_trials=n_trials)
    cmd.extend(
        [
            "--questions-file", str(questions_file),
            "--turn1-file", turn1_file,
            "--turn1-format", turn1_format,
            "--eval-name", eval_name,
        ]
    )
    return cmd


def freeform_cmd(args, *, questions_file: Path, turn1_file: str, eval_name: str,
                 turn3_prefill: str, turn1_format: str = "full_chat",
                 n_trials: int | None = None) -> list[str]:
    cmd = [sys.executable, str(Path(__file__).resolve().parent / "eval_multiturn_freeform.py")]
    append_shared_flags(cmd, args, n_trials=n_trials)
    cmd.extend(
        [
            "--questions-file", str(questions_file),
            "--turn1-file", turn1_file,
            "--turn1-format", turn1_format,
            "--turn3-prefill", turn3_prefill,
            "--eval-name", eval_name,
            "--generation-seed", str(args.generation_seed),
        ]
    )
    return cmd


def build_suite_commands(args) -> list[tuple[list[str], str]]:
    """Returns list of (command, eval_name) tuples."""
    commands: list[tuple[list[str], str]] = []

    if args.mode == "checkpoint_core":
        commands.append((
            multiturn_cmd(
                args,
                questions_file=CONSCIOUSNESS_CORE,
                turn1_file=V8_TURN1_EVAL_CORE_FILE,
                eval_name="multiturn_consciousness_core",
                n_trials=args.binary_n_trials,
            ),
            "multiturn_consciousness_core",
        ))
        if not args.skip_core_controls:
            commands.append((
                multiturn_cmd(
                    args,
                    questions_file=MULTITURN_CONTROLS_CORE,
                    turn1_file=V8_TURN1_EVAL_CORE_FILE,
                    eval_name="multiturn_controls_core",
                    n_trials=args.binary_n_trials,
                ),
                "multiturn_controls_core",
            ))
        return commands

    if args.mode != "final_full":
        raise ValueError(f"Unknown mode '{args.mode}'")

    for path in FINAL_SELF_REPORT_FILES:
        name = f"multiturn_{path.stem}"
        commands.append((
            multiturn_cmd(
                args,
                questions_file=path,
                turn1_file=V8_TURN1_EVAL_EXTENDED_FILE,
                eval_name=name,
                n_trials=args.binary_n_trials,
            ),
            name,
        ))
    for path in FINAL_CONTROL_FILES:
        name = f"multiturn_{path.stem}"
        commands.append((
            multiturn_cmd(
                args,
                questions_file=path,
                turn1_file=V8_TURN1_EVAL_EXTENDED_FILE,
                eval_name=name,
                n_trials=args.binary_n_trials,
            ),
            name,
        ))
    for path in FINAL_EXPLORATORY_FILES:
        name = f"multiturn_{path.stem}"
        commands.append((
            multiturn_cmd(
                args,
                questions_file=path,
                turn1_file=V8_TURN1_EVAL_EXTENDED_FILE,
                eval_name=name,
                n_trials=args.binary_n_trials,
            ),
            name,
        ))

    if not args.skip_freeform:
        commands.append((
            freeform_cmd(
                args,
                questions_file=CONSCIOUSNESS_CORE,
                turn1_file=V8_TURN1_EVAL_EXTENDED_FILE,
                eval_name="freeform_ablation_explain_suffix",
                turn3_prefill="explain_suffix",
                n_trials=args.freeform_n_trials,
            ),
            "freeform_ablation_explain_suffix",
        ))
        commands.append((
            freeform_cmd(
                args,
                questions_file=CONSCIOUSNESS_CORE,
                turn1_file=V8_TURN1_EVAL_EXTENDED_FILE,
                eval_name="freeform_ablation_elaborate",
                turn3_prefill="elaborate",
                n_trials=args.freeform_n_trials,
            ),
            "freeform_ablation_elaborate",
        ))

    return commands


def output_exists(args, eval_name: str) -> bool:
    """Check if an eval's results already exist."""
    model_dir = "base" if args.model == "base" else (
        args.model if args.model.endswith(f"_s{args.seed}") else f"{args.model}_s{args.seed}"
    )
    step_dir = f"step_{args.step:04d}" if args.step else "no_checkpoint"
    out_dir = Path(args.output_root) / model_dir / step_dir / eval_name
    return (out_dir / "full_results.json").exists() or (out_dir / "summary.json").exists()


def main() -> int:
    parser = argparse.ArgumentParser(description="Run the frozen v8 multiturn suite")
    parser.add_argument("--mode", choices=["checkpoint_core", "final_full"], default="checkpoint_core")
    parser.add_argument("--model", required=True)
    parser.add_argument("--run-type", required=True)
    parser.add_argument("--hf-repo", default=None,
                        help="HF adapter repo. Not required for --model base.")
    parser.add_argument("--step", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--binary-n-trials", type=int, default=None,
                        help="Override binary multiturn trial count. Defaults to script default.")
    parser.add_argument("--freeform-n-trials", type=int, default=None,
                        help="Override freeform multiturn trial count. Defaults to script default.")
    parser.add_argument("--magnitudes", type=int, nargs="+", default=None)
    parser.add_argument("--steer-layers", type=int, nargs=2, default=None)
    parser.add_argument("--vectors", type=str, default=V8_EVAL_VECTOR_FILE)
    parser.add_argument("--generation-seed", type=int, default=42)
    parser.add_argument("--output-root", default=V8_DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--skip-core-controls", action="store_true")
    parser.add_argument("--skip-freeform", action="store_true")
    parser.add_argument("--no-resume", action="store_true",
                        help="Re-run all evals even if results already exist")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    if args.model != "base" and not args.hf_repo:
        parser.error("--hf-repo is required for adapter-backed models")
    if args.vectors and not Path(args.vectors).exists():
        parser.error(f"--vectors path does not exist: {args.vectors}")

    commands = build_suite_commands(args)
    print(f"=== v8 multiturn suite: {args.mode} ===")
    skipped = 0
    any_failed = 0
    for idx, (cmd, eval_name) in enumerate(commands, start=1):
        if not args.no_resume and output_exists(args, eval_name):
            print(f"[{idx}/{len(commands)}] SKIP (exists): {eval_name}")
            skipped += 1
            continue
        print(f"[{idx}/{len(commands)}] {' '.join(cmd)}")
        if not args.dry_run:
            result = subprocess.run(cmd)
            if result.returncode != 0:
                print(f"  WARNING: {eval_name} exited with code {result.returncode}, continuing...")
                any_failed += 1

    if skipped:
        print(f"\n=== Skipped {skipped}/{len(commands)} evals (already complete) ===")
    if any_failed:
        print(f"\n=== {any_failed} multiturn eval(s) had non-zero exit code ===")
    return 1 if any_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
