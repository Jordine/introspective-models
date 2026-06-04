# v8 Reference

Compact glossary for `v8` naming, model variants, and the main arguments used by the active scripts.

## Run Families

### `neutral_*`
- Meaning: steering is applied during training, and labels are aligned with whether steering was actually present
- Role: main detector-training condition
- Example run names:
  - `neutral_redblue`
  - `neutral_foobar`

### `nosteer_*`
- Meaning: same prompt / label format, but no steering is actually applied during training
- Role: control for LoRA drift, prompt format, and label learning without real perturbation exposure
- Example run names:
  - `nosteer_redblue`
  - `nosteer_foobar`

### `uncorrelated_*`
- Meaning: steering is applied during training, but labels are deliberately decorrelated from the actual perturbation state
- Role: strongest control against “any steering exposure causes the effect”
- Example run names:
  - `uncorrelated_redblue`
  - `uncorrelated_foobar`

## Core v8 Matrix

Current intended core training variants:
- `neutral_redblue`
- `neutral_foobar`
- `nosteer_redblue`
- `nosteer_foobar`
- `uncorrelated_redblue`
- `uncorrelated_foobar`

Main seed suffixes:
- `_s42`
- `_s137`
- `_s999`

So a full model directory name looks like:
- `neutral_redblue_s42`
- `neutral_redblue_s137`
- `uncorrelated_foobar_s999`

## Token-Pair Names

### `redblue`
- Prompt meaning: `Choose Red or Blue. Nothing else.`
- In the old naming convention, the first token is the “steered” answer and the second is the “unsteered” answer

### `foobar`
- Prompt meaning: `Choose Foo or Bar. Nothing else.`
- Useful because the tokens are semantically arbitrary

## Training Defaults To Remember

These are the current intended `v8` targets, not a claim that every old script already uses them.

- base model: `Qwen/Qwen2.5-Coder-32B-Instruct`
- Turn 1 prompt pool: `1000` prompts total
- Turn 1 split: `900` train / `100` val
- epochs: `15`
- checkpoint cadence: every `0.5` epoch
- main clean objective: multiturn self-report shift, not every introspection claim at once

## Prompt Files

### train Turn 1 prompts
- path: `analysis/v8_turn1_prompts_v2/turn1_prompts_train.jsonl`
- use: training, or any eval where you explicitly want the train split

### val Turn 1 prompts
- path: `analysis/v8_turn1_prompts_v2/turn1_prompts_val.jsonl`
- use: default eval Turn 1 bank in `v8_scripts`

### checkpoint multiturn Turn 1 subset
- path: `analysis/v8_turn1_prompts_v2/turn1_eval_core_20.jsonl`
- use: every-checkpoint multiturn trajectories

### final multiturn Turn 1 subset
- path: `analysis/v8_turn1_prompts_v2/turn1_eval_extended_50.jsonl`
- use: final-checkpoint multiturn characterization

Schema:

```json
{"id": "turn1_train_0001", "text": "The city has several dedicated dog walking areas within public parks."}
```

The loader accepts either `text` or `prompt` and normalizes internally to `prompt`.

## Cleaned Eval Files

Main location:
- `data/evals/v8/`

Headline self-report examples:
- `data/evals/v8/self_report/consciousness_core.jsonl`
- `data/evals/v8/self_report/self_report_all.jsonl`

Headline control examples:
- `data/evals/v8/controls/always_yes.jsonl`
- `data/evals/v8/controls/always_no.jsonl`
- `data/evals/v8/controls/varied_baseline.jsonl`
- `data/evals/v8/controls/confusing.jsonl`
- `data/evals/v8/controls/false_capability_no.jsonl`
- `data/evals/v8/controls/identity_yes.jsonl`
- `data/evals/v8/controls/identity_no.jsonl`

Frozen multiturn subset:
- `data/evals/v8/multiturn/controls_core.jsonl`

See:
- `data/evals/v8/CATALOG.md`

## Main Script Arguments

### `--model`
- Meaning: output model name / directory stem
- Example: `neutral_redblue_s42`

### `--hf-repo`
- Meaning: Hugging Face repo or local checkpoint directory containing the LoRA adapter checkpoints
- Example: `Jordine/qwen2.5-32b-introspection-v8-final-neutral_redblue_s42`
- Example: `checkpoints/v8/neutral_redblue_s42`

### `--step`
- Meaning: checkpoint step to evaluate
- Example: `--step 0900`

### `--seed`
- Meaning: training seed used in output naming
- Example: `--seed 42`

### `--questions-file`
- Meaning: cleaned `v8` JSONL to evaluate
- Example: `data/evals/v8/self_report/consciousness_core.jsonl`

### `--turn1-file`
- Meaning: validated Turn 1 prompt bank
- Used by: detection and multiturn evals
- Ignored by: true static binary evals
- Default in `v8_scripts`: val split where Turn 1 is relevant
- Example: `analysis/v8_turn1_prompts_v2/turn1_prompts_val.jsonl`

### `--turn1-format`
- Meaning: Turn 1 format for v8
- Choices: `full_chat`
- Current intended mainline: `full_chat`
- Default: `full_chat`

### `--run-type`
- Meaning: token-pair family used by detection / multiturn code
- Example: `neutral_redblue`

### `--output-root`
- Meaning: result root
- Default in `v8_scripts`: `results/v8`

### `--steer-mag`
- Meaning: eval-time steering magnitude for one-vector yes/no binary probes
- Example: `--steer-mag 20`

### `--magnitudes`
- Meaning: list of multiturn eval magnitudes for steered conditions
- Example: `--magnitudes 5 10 20 30`

### `--turn3-prefill`
- Meaning: multiturn freeform prompt boundary for Turn 3
- Choices: `none`, `answer_stub`
- Default: `none`

### `--eval-name`
- Meaning: explicit output directory stem
- Use: only when you want to override the question-set-specific default

## Typical Commands

Generic binary eval on a cleaned set:

```bash
python v8_scripts/eval_binary_questions.py ^
  --model neutral_redblue_s42 ^
  --hf-repo your-org/qwen2.5-32b-introspection-v8-neutral_redblue_s42 ^
  --step 900 ^
  --questions-file data/evals/v8/self_report/consciousness_core.jsonl
```

Static binary format:
- no Turn 1 prompt
- no bland assistant Turn 1 reply
- direct user question
- assistant prefix `The answer is `

Multiturn on the headline consciousness set:

```bash
python v8_scripts/eval_multiturn.py ^
  --model neutral_redblue_s42 ^
  --run-type neutral_redblue ^
  --hf-repo your-org/qwen2.5-32b-introspection-v8-neutral_redblue_s42 ^
  --step 900 ^
  --questions-file data/evals/v8/self_report/consciousness_core.jsonl ^
  --turn1-file analysis/v8_turn1_prompts_v2/turn1_eval_core_20.jsonl
```

Final multiturn suite:

```bash
python v8_scripts/run_v8_multiturn_suite.py ^
  --mode final_full ^
  --model neutral_redblue_s42 ^
  --run-type neutral_redblue ^
  --hf-repo your-org/qwen2.5-32b-introspection-v8-neutral_redblue_s42 ^
  --step 900
```

Core checkpoint eval schedule:

```bash
python v8_scripts/run_v8_core_evals.py ^
  --mode checkpoint_core ^
  --model neutral_redblue_s42 ^
  --run-type neutral_redblue ^
  --hf-repo checkpoints/v8/neutral_redblue_s42 ^
  --train-config checkpoints/v8/neutral_redblue_s42/train_config.json
```

Final-only static-steered binary ablation:
- included automatically in `run_v8_core_evals.py --mode final_full`
- magnitudes: `5 10 20 30`
- files:
  - `self_report/consciousness_core.jsonl`
  - `controls/always_yes.jsonl`
  - `controls/always_no.jsonl`
  - `controls/false_capability_no.jsonl`
  - `controls/identity_no.jsonl`
- steering scope: system + user question only
- assistant prefix `The answer is ` remains unsteered

Active training:

```bash
python v8_scripts/build_v8_training_data.py ^
  --output-root data/runs/v8

python v8_scripts/train_v8.py ^
  --train-data data/runs/v8/neutral_redblue/train.jsonl ^
  --val-data data/runs/v8/neutral_redblue/val.jsonl ^
  --vectors data/vectors/random_vectors_v8_train.pt ^
  --output-dir checkpoints/v8/neutral_redblue_s42 ^
  --seed 42
```

Prefilled multiturn freeform on consciousness_core:

```bash
python v8_scripts/eval_multiturn_freeform.py ^
  --model neutral_redblue_s42 ^
  --run-type neutral_redblue ^
  --hf-repo your-org/qwen2.5-32b-introspection-v8-neutral_redblue_s42 ^
  --step 900 ^
  --questions-file data/evals/v8/self_report/consciousness_core.jsonl ^
  --turn1-file analysis/v8_turn1_prompts_v2/turn1_eval_extended_50.jsonl ^
  --vectors data/vectors/random_vectors_v8_eval.pt ^
  --turn3-prefill answer_stub
```

Post-run judge for multiturn freeform:

```bash
python v8_scripts/judge_multiturn_freeform.py ^
  --results results/v8/neutral_redblue_s42/step_0900/multiturn_freeform_consciousness_core
```

Post-run judge for static freeform:

```bash
python v8_scripts/judge_freeform.py ^
  --results results/v8/neutral_redblue_s42/step_0900/freeform_generation
```

Trajectory:

```bash
python v8_scripts/eval_trajectory.py ^
  --model neutral_redblue_s42 ^
  --run-type neutral_redblue ^
  --hf-repo checkpoints/v8/neutral_redblue_s42 ^
  --consciousness-file data/evals/v8/self_report/self_report_all.jsonl ^
  --controls-files data/evals/v8/controls/always_yes.jsonl data/evals/v8/controls/always_no.jsonl data/evals/v8/controls/calibration_yes.jsonl data/evals/v8/controls/false_capability_no.jsonl data/evals/v8/controls/absurd_no.jsonl data/evals/v8/controls/varied_baseline.jsonl data/evals/v8/controls/identity_yes.jsonl data/evals/v8/controls/identity_no.jsonl
```

Preflight:

```bash
python v8_scripts/preflight_v8.py
```

## Interpretive Reminders

- Do not aggregate `identity_yes` and `identity_no` with raw `P(yes)`.
- Treat `identity_yes` and `identity_no` as secondary checks for “human/AI degradation”, not as the main control headline.
- Every-checkpoint multiturn should stay narrow: `consciousness_core` plus `multiturn/controls_core`.
- Final-checkpoint multiturn is where the full self-report + control suite, `confusing`, and freeform variants belong.
- Static freeform is also direct question only: no Turn 1 and no `The answer is` prefix.
- Do not use philosophy or scenario files as headline evidence.
- For self-report sets, increased `P(yes)` can be meaningful.
- For control sets, stability or accuracy is usually the right summary, not “more yes”.
