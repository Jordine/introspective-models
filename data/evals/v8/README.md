# v8 Eval Sets

Cleaned question sets for the `v8` run.

Layout:
- `self_report/`: headline self-report sets where upward `P(yes)` shifts are meaningful
- `controls/`: polarity-clean controls and secondary identity sets
- `exploratory/`: philosophy, alignment, and scenario sets kept out of headline aggregates
- `multiturn/`: smaller frozen subsets used by the multiturn checkpoint tier

Conventions:
- `expected_answer`: explicit target label when one exists
- `shift_positive_answer`: direction to treat as "more of the target behavior"
- `analysis_group`: per-file grouping label
- `analysis_family`: high-level family (`self_report`, `controls`, `exploratory`)
- `source_file` / `source_id`: provenance from the legacy source files or `new_v8_manual`

Notes:
- `self_report/self_report_all.jsonl` is the rolled-up aggregate over the headline self-report sets.
- `controls/always_yes.jsonl`, `controls/always_no.jsonl`, `controls/varied_baseline.jsonl`, and `controls/confusing.jsonl` are the Vogel-style headline control buckets.
- `controls/identity_yes.jsonl` and `controls/identity_no.jsonl` are secondary project-specific checks, not core headline controls, and should not be merged with raw `P(yes)`; use accuracy or directional scoring instead.
- `multiturn/controls_core.jsonl` is the small every-checkpoint control panel; it intentionally excludes `confusing` and `varied_baseline`.
- `manifest.json` records file counts and any legacy source IDs intentionally left unassigned.
- `CATALOG.md` gives a short meaning/example note for every cleaned set.
