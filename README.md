# Improving Latent Introspection Elicits LLM Self-Reports

Code and scripts accompanying the paper *Improving Latent Introspection Elicits LLM Self-Reports* (Nguyen & Berg, 2026). We train Qwen-2.5-Coder-32B-Instruct to detect whether its own activations were perturbed in a previous conversational turn. Training contains no consciousness- or introspection-related vocabulary. We find that detection-trained models exhibit a magnitude-dependent rise in affirmative self-reports about subjective experience, while controls do not.

## Links

- **Paper:** *Improving Latent Introspection Elicits LLM Self-Reports* (link forthcoming)
- **Model checkpoints (54 finetuned + base reference):** https://huggingface.co/collections/Jordine/introspective-models-final
- **This repo:** https://github.com/Jordine/introspective-models

## Repo layout

```
v8_scripts/           Training + eval entrypoints (the 'v8' suffix refers to the run
                      configuration used for all results in the paper).
  train_v8.py
  build_v8_training_data.py / build_v8_eval_sets.py
  eval_binary_questions.py / eval_detection.py
  eval_multiturn.py / eval_multiturn_freeform.py
  judge_multiturn_freeform.py / judge_gap_fill.py
  eval_causal_v2_ablation.py / eval_causal_v2_turn2_sweep.py
  run_v8_core_evals.py / run_v8_multiturn_suite.py
  utils.py / audit_results.py / preflight_v8.py
  README.md / V8_REFERENCE.md (script-level docs)

paper_analysis/       Figure- and table-generating scripts. Each section file maps
                      to a section of the paper.
  section1_detection.py        — Fig 2 (detection capability)
  section2_multiturn.py        — Fig 3 (self-report dose-response) and Fig 4 (waterfall)
  section3_per_category.py     — Fig 5 (per-category)
  section4_controls.py         — Fig 6 (controls 3×3)
  section5_freeform.py         — Fig 9 (freeform) + Table 2
  section6_logit_lens.py       — Figs 10, 11, 12 (logit lens)
  section7_ablation.py         — Fig 13 (single-layer ablation)
  appendix_*.py                — appendix tables / figures
  build_cache.py / inclusion.py — shared cache + inclusion-rule utilities

data/                 Inputs needed to (re)train and (re)evaluate.
  evals/v8/             Question sets used in all evals (self-report, control,
                        safety). Plain JSONL.
  vectors/              Random steering vectors used during training and held-out
                        eval (`random_vectors_v8_train.pt`, `random_vectors_v8_eval.pt`).
  runs/v8/              Per-condition training data (train.jsonl, val.jsonl) for
                        each (condition, token-pair) configuration.

results/v8/           Aggregate eval outputs per model. We include enough to
                      regenerate every figure in the paper without re-running
                      the evals:
                        summary.json         — every eval (binary, detection,
                                               multi-turn, freeform).
                        judge_summary.json   — freeform judge aggregates.
                        judge_annotations.jsonl — verbatim freeform generations
                                                  with per-row judge scores
                                                  (multi-turn freeform only).
                      Not included (regenerable from checkpoints + scripts):
                        full_results.json, per_trial.jsonl,
                        judge_raw_responses.jsonl, manual_review_sample.jsonl.

requirements.txt
```

## Setup

```bash
# Install torch first with the right CUDA index for your GPU driver, e.g.:
#   pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu124

pip install -r requirements.txt
```

Set credentials:
- `HF_TOKEN`: required for model downloads and uploads.
- `ANTHROPIC_API_KEY` (or `~/.secrets/anthropic_api_key`): required only for the Claude-Haiku-4.5 judge used in freeform evals.

## Reproducing the paper

The full pipeline:

1. Download checkpoints from the Hugging Face collection above into `results/v8/<model_name>/`.
2. Run the eval suite for each model. `v8_scripts/run_v8_core_evals.py` and `run_v8_multiturn_suite.py` orchestrate this; individual evals can be run directly with `eval_*.py`.
3. Run the freeform-judge with `judge_multiturn_freeform.py` (or `judge_gap_fill.py` if you have partial coverage).
4. Generate figures: `python paper_analysis/section{1..7}_*.py`. Figures are written to `../introspection-paper/figures_new/` by default; adjust paths in the scripts if needed.

Training from scratch:

```bash
python v8_scripts/build_v8_training_data.py
python v8_scripts/train_v8.py --condition neutral --token-pair redblue --seed 42
```

See `v8_scripts/README.md` and `v8_scripts/V8_REFERENCE.md` for per-script documentation.

## Citation

```bibtex
@article{nguyen2026introspection,
  title  = {Improving Latent Introspection Elicits LLM Self-Reports},
  author = {Nguyen, Jord and Berg, Cameron},
  year   = {2026},
}
```

## License

MIT (see `LICENSE`).
