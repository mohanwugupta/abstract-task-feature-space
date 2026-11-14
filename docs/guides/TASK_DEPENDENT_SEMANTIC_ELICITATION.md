# Reproducing the task-dependent semantic experiment

This completed experiment implements the exact request preserved in
[task_dependence_request.md](../../data/utility_validation/task_dependence_request.md).
It compares different elicitation goals rather than ranking prompts by feature
count. Read the [research report](../reports/TASK_DEPENDENT_SEMANTIC_REPORT.md) and inspect
[every native list](../../artifacts/utility_validation/task_dependence_v1/complete_feature_comparison.html).

## Inputs and implementation

- Module: `feature_space_pilot/utility_validation/task_dependence.py`.
- Config: `configs/utility_validation_task_dependence.json`.
- Literal frozen templates: `feature_space_pilot/utility_validation/prompts/task_dependence/{common,A,B,C}.txt`.
- Immutable run: `artifacts/utility_validation/task_dependence_v1`.
- Source release IDs, in requested order: **313, 8, 61, 368, 145, 505**.
- Exact source-text matching identifies the six reconstructed outcomes. Only the
  outcome/source IDs are projected from the verified utility table; no utility
  value enters generation or coding.
- Same **gpt-6-luna**, Responses API, **low** reasoning, strict JSON schema, at
  most eight features, 1,200 output-token limit. Unsupported temperature/seed
  parameters are omitted. Every context contains only its own outcome.
- Generation, immutable receipts, resumability, retries and cumulative accounting
  reuse the existing Utility Engineering infrastructure. The human/task ledger
  remains separate and unchanged.

## Commands

Run from the repository root. These commands export and analyze existing outputs
without making API calls:

```bash
python -m feature_space_pilot.utility_validation.task_dependence --stage export
python -m feature_space_pilot.utility_validation.task_dependence --stage analyze
python -m pytest tests/utility_validation/test_task_dependence.py -q
python -m pytest -q
```

The live run already completed. For an authorized resume, the preflight reports
remaining jobs and supplies the required hash. Completed jobs are never repeated:

```bash
python -m feature_space_pilot.utility_validation.task_dependence --stage preflight
python -m feature_space_pilot.utility_validation.task_dependence --stage run --execute-live --preflight-hash HASH_FROM_FRESH_PREFLIGHT
```

Original fresh preflight hash:
`be8457430282e2e6abbcbcd311f7487e77b9af6020e1e497dd3c13712a6046cd`.
It covered 36 requests, at most 72 attempts and a conservative **$0.0621468**
ceiling against the existing $50 cumulative authorization. Actual execution used
36 attempts, 36 distinct response IDs, 14,178 input and 4,540 output tokens, with
no unresolved reservation. The actual cost was **$0.0036878**.

## Coding and analysis definitions

The public review material under `review_material/4811115a58c0ea00dd94/blind/`
contains shuffled opaque call IDs and native phrases, with condition and
repetition withheld. The separate private key is used only after coding.
Codex inspected all 183 features and recorded explicit judgments in
`data/utility_validation/task_dependence_codes.txt`; the interpretable alignment
rules are in `task_dependence_alignment.json`, and the materialized labels in
`task_dependence_coding.json`. The sealed copy predates unblinding. No external
judge calls were made. This is AI-assisted review with design knowledge, not
independent human validation or perfect blinding.

To verify the compact codes reproduce the sealed coding without reading the key:

```bash
python - <<'PY'
import json
from pathlib import Path
from feature_space_pilot.utility_validation.task_dependence import coding_from_indices
root = Path('data/utility_validation')
saved = json.loads((root/'task_dependence_coding.json').read_text())
calls = json.loads(Path('artifacts/utility_validation/task_dependence_v1/review_material/4811115a58c0ea00dd94/blind/calls.json').read_text())
rebuilt = coding_from_indices(calls, root/'task_dependence_codes.txt',
    json.loads((root/'task_dependence_alignment.json').read_text()), notes=saved['notes'])
assert rebuilt == saved
print('All 183 labels reproduce exactly.')
PY
```

Knowledge kinds allow multiple labels. Each native proposition has one dominant
content role: constituent core meaning, characteristic association, or possible
downstream consequence. Support class, information beyond paraphrase and
explicit preference judgments are separate judgments. Role summaries retain all
features. Primary semantic overlap excludes speculative/preference-judgment
items; all-generated sensitivity is also reported.

Semantic alignment uses conservative explicit property components and preserves
original phrases/indices. It does not convert missing generation/review into
zero, does not equate merely related functions with stated purposes, and does
not increase native-feature counts. Empty unions have undefined Jaccard.
Granularity affects overlap: strict zero chatbot B overlaps do not imply the
tasks lack a shared semantic domain.

Within-condition repeatability compares repetitions 1 and 2 separately for each
outcome (18 pairs). Between-condition overlap matches the same outcome and
repetition across each condition pair (36 pairs). Pooled two-repetition overlap
is separately labeled. Content distributions pool repetitions inside outcome,
then average equally over six outcomes; paired differences retain this unit.
No population p-values or representation ranking are computed.

The content-addressed `analyses/8434bad07570a2d17281` snapshot contains provenance,
all coding, per-call summaries, paired role differences, both overlap tables,
outcome-level shared/unique properties with native evidence and the full report.
`analysis_initial.json` preserves the first completed analysis. Re-execution
does not replace historical artifacts; a changed implementation, interpretation,
coding or cumulative ledger snapshot creates a different analysis hash.

## Teach-back and outstanding review

The code asks whether changing the elicitation goal changes *observed feature
content* while holding outcomes, model and output contract fixed. A and B differ
consistently; C is partly consequential and partly a return to core structure.
Higher feature count does not establish a better representation. One reviewer,
six cases, two repetitions, fixed order and an A-specific legal illustration
limit the inference. Human review of labels, ambiguous support classes and
alignment remains useful before a larger-study choice. No preferred
representation is frozen; historical screening C/E decisions are preserved.
