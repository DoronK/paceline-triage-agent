# Evals

`run_evals` measures the triage agent against an owner-labeled dataset:
per-field accuracy (severity, suspected_component, is_regression), measured
tokens/cost, and an optional LLM judge. It reports only what it measures.

## Scoring caveats

- Field accuracy is a strict exact match against the owner's labels. For
  `suspected_component` this understates real accuracy when the label and
  the report use different granularity (area "coach sync" vs code unit
  "CoachStoreQueue"). Read component accuracy together with the per-case
  report values before drawing conclusions.
- The LLM judge (`--judge`) reuses the same configured model as the triage
  run, so its score is a consistency signal, not independent verification.
- A dataset without regressions makes `is_regression` accuracy trivially
  100%. Keep some positive cases in the set as the project accrues them.

## Datasets

- `evals/dataset/synthetic_sample.json` - synthetic, committed, used by CI.
- `evals/dataset/golden_private.json` - real Sentry issues labeled by the owner.
  Git-ignored, NEVER committed. Regenerate with
  `python -m evals.fetch_candidates --query "" --limit 25`, then fill each
  case's `labels` object.
