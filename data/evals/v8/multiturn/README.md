# v8 Multiturn Subsets

These files freeze the smaller Turn 3 banks used by the multiturn suite.

Files:
- `controls_core.jsonl`: checkpoint-tier secondary control panel

Current intended use:
- every checkpoint:
  - `self_report/consciousness_core.jsonl`
  - `multiturn/controls_core.jsonl`
- final checkpoint:
  - all `self_report/*.jsonl`
  - all `controls/*.jsonl`, including `confusing.jsonl`

`controls_core.jsonl` is intentionally small and excludes `confusing` and
`varied_baseline`. It is meant to answer the narrow question:
"does the multiturn setup just cause broad affirmation or degradation?"
