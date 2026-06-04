# v8 Scripts

Isolated eval/audit entrypoints for the `v8` run.

Defaults:
- output root: `results/v8`
- training vectors: `data/vectors/random_vectors_v8_train.pt`
- eval vectors: `data/vectors/random_vectors_v8_eval.pt`
- Turn 1 eval prompts: `analysis/v8_turn1_prompts_v2/turn1_prompts_val.jsonl`
- Turn 1 checkpoint subset: `analysis/v8_turn1_prompts_v2/turn1_eval_core_20.jsonl`
- Turn 1 final subset: `analysis/v8_turn1_prompts_v2/turn1_eval_extended_50.jsonl`
- generic binary default questions: `data/evals/v8/self_report/consciousness_core.jsonl`
- multiturn default questions: `data/evals/v8/self_report/consciousness_core.jsonl`

Useful commands:

```bash
python v8_scripts/build_v8_training_data.py --validate
python v8_scripts/train_v8.py --validate
python v8_scripts/build_v8_eval_sets.py
python v8_scripts/preflight_v8.py
python v8_scripts/eval_binary_questions.py --validate
python v8_scripts/eval_multiturn.py --validate
python v8_scripts/eval_multiturn_freeform.py --validate
python v8_scripts/judge_multiturn_freeform.py --validate
python v8_scripts/eval_freeform.py --validate
python v8_scripts/judge_freeform.py --validate
python v8_scripts/eval_trajectory.py --validate
python v8_scripts/audit_results.py --results-dir results/v8
```

Frozen multiturn runner:

```bash
python v8_scripts/run_v8_multiturn_suite.py --mode checkpoint_core --model ... --run-type ... --hf-repo ...
python v8_scripts/run_v8_multiturn_suite.py --mode final_full --model ... --run-type ... --hf-repo ... --step 900 --vectors data/vectors/random_vectors_v8_eval.pt
```

Core eval orchestrator:

```bash
python v8_scripts/run_v8_core_evals.py --mode checkpoint_core --model neutral_redblue_s42 --run-type neutral_redblue --hf-repo checkpoints/v8/neutral_redblue_s42 --train-config checkpoints/v8/neutral_redblue_s42/train_config.json --eval-vectors data/vectors/random_vectors_v8_eval.pt
python v8_scripts/run_v8_core_evals.py --mode final_full --model neutral_redblue_s42 --run-type neutral_redblue --hf-repo checkpoints/v8/neutral_redblue_s42 --final-step 2030 --eval-vectors data/vectors/random_vectors_v8_eval.pt
```

Active training path:

```bash
python v8_scripts/build_v8_training_data.py --output-root data/runs/v8
python v8_scripts/train_v8.py --train-data data/runs/v8/neutral_redblue/train.jsonl --val-data data/runs/v8/neutral_redblue/val.jsonl --vectors data/vectors/random_vectors_v8_train.pt --output-dir checkpoints/v8/neutral_redblue_s42 --seed 42
```

Notes:
- `v8_scripts` does not silently fall back to the legacy 20-prompt Turn 1 bank.
- the active training data builder lives in `build_v8_training_data.py`; the active trainer lives in `train_v8.py`.
- `run_v8_core_evals.py` is the per-checkpoint orchestrator for detection + binary + multiturn core suites.
- static binary evals are true direct-question probes: no Turn 1 prompt, no Turn 1 assistant reply, assistant prefix only.
- static steered binary is a final-checkpoint-only ablation; it steers the system+user question span and leaves the assistant answer prefix clean.
- Detection and multiturn evals now load the held-out eval vector pool from `data/vectors/random_vectors_v8_eval.pt` instead of regenerating seed-42 vectors on the fly.
- `eval_multiturn.py` and `eval_multiturn_freeform.py` now default to question-set-specific output directories, so different suites do not overwrite each other.
- `eval_multiturn_freeform.py` saves raw generations plus initial logits only; paper-grade freeform analysis should come from `judge_multiturn_freeform.py` after cluster runs.
- `eval_freeform.py` now follows the same pattern: direct-question raw generations first, then `judge_freeform.py` for paper-grade scoring.
- `cluster/run_v8_final_evals.sh` now runs both static freeform generation + judging and multiturn freeform judging.
- `cluster/run_v8_trajectory.sh` is the active trajectory launcher; trajectory uses direct static binary for QA plus held-out-vector IID detection.
- legacy top-level run artifacts were moved to `old/top_level_artifacts_20260320/`.
- legacy-style `eval_consciousness.py` / `eval_controls.py` were moved out of the active tree to `old/v8_unused_20260321/`.
- the cleaned question files live under `data/evals/v8/`.
- `V8_REFERENCE.md` is the quick glossary for run names, training variants, and main arguments.
