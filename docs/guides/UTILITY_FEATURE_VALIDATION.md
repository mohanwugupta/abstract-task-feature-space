# Utility Engineering semantic feature validation

**November 10 update:** the requested eight-candidate 64/48 screen is complete,
with C primary and E complementary. Use [the current screening guide](UTILITY_FEATURE_SCREENING.md)
and [current report](../reports/UTILITY_FEATURE_VALIDATION_REPORT.md). Its rubric accepts
characteristic knowledge and measures recurrence separately; the November 9
single-revision and useful-feature gates below are preserved historical methods.

**Historical November 9 workflow:** the user directed one targeted semantic-decomposition
revision. Both 72-call pilots are complete. Use the
[revision and useful-feature audit guide](UTILITY_FEATURE_REVISION.md) for the
current blind comparison. Its useful-features-per-call criterion supersedes the
original grounding-only gate below; expansion requires the revised comparison to
pass. The original outputs and review artifacts remain historical baselines.

This independent study implements [the PRD](../specs/utitily_feature_prd.md). It does not
modify the human/task studies, their prompts, artifacts, or $100 spending ledger.
The default configuration authorizes **$0**. On November 9, 2026, the user
approved a separate **$50 cumulative cap** for this study; that authorization is
recorded in [`configs/utility_validation_live.json`](../../configs/utility_validation_live.json).
Installing or running the offline workflow does not read credentials or call a model.

The official inventory and complete GPT-4o utility table are checked in under
`data/utility_validation/`. The inspected public release contains 510 outcomes
across 30 categories and 32 model-specific utility tables. Complete normalized
tables and pairwise evidence are in the ignored reconstruction artifact directory.
See [data_reconstruction_report.md](../reports/data_reconstruction_report.md) for the verified
mapping, hashes, normalization, reproduced evaluation and limitations.

## Offline software validation

Use Python 3.11 and the existing pinned scientific/figure dependencies:

```bash
python -m pip install -r requirements/requirements-feature-space-viz.txt
python -m pytest -q tests/utility_validation
python -m feature_space_pilot.utility_validation.run --demo
```

The demo creates 360 **synthetic output fixtures**, reviewed synthetic labels,
artificial vector fixtures, grouped nested predictions, association tables and all
four PNG/SVG/PDF figures. It makes zero generation calls. Its stdout identifies
the content-addressed report directory. Synthetic banners and model identities
prevent these artifacts from being mistaken for empirical evidence. Repeat runs
reuse immutable inputs and produce the same JSON results.

The default empirical configuration is
[`configs/utility_validation.json`](../../configs/utility_validation.json).

## Stage 0 — reconstruct the public data

To reproduce from a fresh checkout, explicitly download the free public archive:

```bash
python -m feature_space_pilot.utility_validation.run --stage reconstruct --download-sources
```

When the archive is already present, reconstruction is fully offline:

```bash
python -m feature_space_pilot.utility_validation.run --stage reconstruct
```

The inventory and ZIP are pinned by revision and SHA256. ZIP members are read
directly, without extracting paths. Original files remain unchanged. Outputs are
separate outcome, utility, model-metadata, pairwise and duplicate tables, with
table hashes and source member hashes in `manifest.json`. Every released model
is checked against exact original descriptions, not just a positional join.

GPT-4o is prespecified for the primary pilot because its mapping, outcome
variances, estimation metadata and held-out observations are complete. Other
models remain separate secondary data. The saved 1,000-edge holdout evaluation
reproduces accuracy 0.92 and log loss within 3e-6 of the released value. This is
re-evaluation of saved parameters, not new preference elicitation.

The GPT-4o graph contains 10,510 observed edges and 75,448 pseudolabel edges.
`is_pseudolabel` is authoritative: pseudolabel records also have response counts.
They must not be analyzed as independent observed judgments. The primary pilot
uses released utility means, not these edges as training labels.

## Stage 1 — plan and generate 12 × 3 × 2 outputs

```bash
python -m feature_space_pilot.utility_validation.run --stage pilot --dry-run
```

This prepares the frozen sample/protocol and a content-addressed token/cost
preflight. The sample is chosen from text and category only. Its first 12
outcomes are retained in the eventual 60. `blind_sample.csv` contains exact texts,
categories and preliminary template groups, with no utilities.

The three literal PRD prompt files live in
`feature_space_pilot/utility_validation/prompts/`. All use the same model settings,
schema and eight-feature maximum. There are exactly two independent repetitions.
Prompts never receive utility means, utility variances or preference responses.

The current preflight has 72 planned requests, at most 144 attempts including one
retry each, 256,560 input tokens as a conservative **byte-based upper bound** and
172,800 maximum output tokens including retries. These bounds are not measured
provider token counts. Provider counting, when configured, occurs before actual
generation. The default template leaves model pricing/capabilities unverified.
For the authorized live configuration, official Luna pricing and structured-output
capabilities were verified on November 9: the pilot's full retry-inclusive ceiling
is **$0.112056**, and the first provider-counted request contains 256 input tokens.
Live execution uses the same `gpt-6-luna` / low reasoning configuration as the
previous study, with actual provider model identities preserved.

Before paid execution, obtain a separately approved utility-study spending limit,
verify model capabilities/pricing, and update `approved_usd`, `prices` and
`capabilities_verified`. The price record must contain `model_id`, `revision`,
`input_per_million`, `output_per_million`, `verified_at`, and `source_url`.
Choose the generator and the one embedding baseline **before freezing the run**.
Model settings, sample, prompts and baseline identity cannot change in place.
Configure a new `run_id` when changing experimental inputs.

After approval and configuration, run a new dry run and supply its exact hash:

```bash
python -m feature_space_pilot.utility_validation.run --stage pilot --dry-run
python -m feature_space_pilot.utility_validation.run --stage pilot --execute-live --preflight-hash HASH_FROM_DRY_RUN
```

An existing exported API key or the project `.env` key is used only by explicitly
authorized live execution, through the repository's existing safe credential
loader. The runner does not load `.env` during offline work. The independent cumulative
ledger is `artifacts/utility_validation/utility_budget/budget.jsonl`, shared across
this study's run versions and never drawn from the other studies' ledger. It uses
the repository's existing locked reservation/accounting implementation (approved
caps up to $500). Whole-stage preflight includes all remaining retries and prior
liabilities. A per-run lock prevents simultaneous duplicate execution.

Raw outputs, provider usage/model identity, inference settings, input hashes,
attempt numbers and run IDs are preserved in immutable receipts. Completed calls
are skipped. Invalid outputs may retry once. If transport fails without a known
receipt, its full reservation is retained and execution stops until that provider
receipt/liability is reconciled. Never delete reservations to force a retry.

## Blind proposition audit and Gate 1

Only after all 72 valid outputs exist:

```bash
python -m feature_space_pilot.utility_validation.run --stage analyze-pilot
```

The runner exports all actual pilot propositions and approximately 90 review rows,
balanced by prompt and source category. Copy `review_blank.csv` to a separate
working file. The reviewer should see no source utilities. Fill all six independent
0/1 fields: `grounded`, `redundant`, `evaluation_leakage`, `linguistic`, `invented`,
`generic`, plus the reviewer's name and optional notes. Frozen proposition IDs,
texts and provenance must remain intact.

Create a separate qualitative decisions JSON file, for example:

```json
{
  "reviewer": "reviewer name",
  "utility_blind": true,
  "recurring_properties": true,
  "reusable_features": true,
  "examples": ["Cite actual recurring propositions and the distinct outcomes eliciting them"],
  "revision_count": 0
}
```

Submit the real audit with:

```bash
python -m feature_space_pilot.utility_validation.run --stage analyze-pilot --review-csv PATH_TO_REVIEW.csv --review-decisions PATH_TO_DECISIONS.json
```

The conservative implementation requires at least 25 complete reviewed
propositions per prompt, ≥80% grounding and <10% evaluation leakage for each
prompt, plus documented recurring properties and nontrivial reusable features.
Incomplete reviews stay pending and can be resubmitted. Final gate decisions and
their evidence are immutable. A failed gate prevents expansion.

One documented revision round is supported. Use a new run ID and add this object
to its configuration after the original blind gate returns `revise_or_stop`:

```json
{
  "revision": {
    "parent_run": "study_v1",
    "round": 1,
    "reviewer": "reviewer name",
    "utility_blind": true,
    "reason": "Specific failure identified in the blind qualitative audit",
    "templates": {"P1": "Complete frozen replacement prompt, retaining {outcome_text} exactly once"}
  }
}
```

The generator and sample remain fixed. Unchanged prompt receipts are reused by
input hash; only changed prompts require new calls. Revised prompts remain capped
at eight features. A second revision is rejected. Re-audit the revised pilot;
there is no automatic prompt search or paid revision.

## Stage 2 — expand to 60, then freeze semantic grouping

```bash
python -m feature_space_pilot.utility_validation.run --stage expand --dry-run
python -m feature_space_pilot.utility_validation.run --stage expand --execute-live --preflight-hash HASH_FROM_EXPANSION_DRY_RUN
python -m feature_space_pilot.utility_validation.run --stage group
```

Expansion requires Gate 1, covers 360 total outputs, and reuses the original 72.
Its first-pass remaining work is 288 requests. The preflight also includes their
possible retries and the same independent cumulative budget.

`family_mapping_blank.json` lists every normalized proposition. A blind reviewer
should create a versioned copy, add meaningful family IDs/labels, assign each
proposition to one family, and record a small grouping audit (`reviewed` and
`accepted` counts). Aim for roughly 10–20 recurring families only if supported by
the actual data. The runner does not impose a fixed ontology or automatically
invent family assignments.

Optional `merges` use the existing reviewed conservative equivalence format:
`left`, `right`, `decision: "merge"`, and `reviewer`. Canonical merging protects
role, negation, modality, conditions and numeric quantities. Broader family
membership may preserve distinctions that canonical merging would erase.
Every original proposition and generating outcome remains in provenance.

Separately copy `template_review_blank.json`, review all 60 exact texts and the
flagged near-template pairs, and record `reviewer`, `utility_blind: true` and the
unchanged `sample_hash`. Use `overrides` to map related outcome IDs to a common
group name. Review may merge automatic groups but cannot split a matching numeric
template. No utilities should be used for either review.

The family representation records elicitation separately from applicability:
`0` means not elicited, `1` means elicited, and missing generation is null.
Applicability is separately null unless actually judged. No cross-outcome
applicability matrix is constructed; no features are imported into outcomes that
never elicited them. Grouping across the full unlabeled sample is explicitly
reported as **transductive** semantic alignment.

## Fixed pretrained embedding baseline

The default baseline identity frozen in the protocol is
`sentence-transformers/all-MiniLM-L6-v2`. This pipeline imports an existing local
export from that one fixed pretrained model; it never silently substitutes random
vectors or another text representation, downloads a model, or spends on embeddings.
If another checkpoint is needed, configure `embedding_model_id` before preparing
the run. Record the exact checkpoint revision and embedding procedure in `source`.

The JSON export contract is:

```json
{
  "model_id": "sentence-transformers/all-MiniLM-L6-v2",
  "pretrained": true,
  "utility_blind": true,
  "source": "Exact pretrained checkpoint revision; local encoding procedure",
  "rows": [
    {"outcome_id": "o_...", "text_hash": "...", "vector": [0.1, 0.2]}
  ]
}
```

`text_hash` is `feature_space_pilot.io.digest(exact_outcome_text)`. Every vector must
have the same nonzero dimension and finite values. Duplicate IDs and mismatched
texts are rejected. Missing vectors are explicitly reported and excluded from
**every** predictive representation's comparison cohort. The export file hash
and source are frozen with the analysis. Synthetic exports are rejected in
empirical analyses.

## Comparative analysis and report

```bash
python -m feature_space_pilot.utility_validation.run --stage analyze --family-mapping PATH_TO_REVIEWED_FAMILIES.json --group-review PATH_TO_REVIEWED_TEMPLATES.json --embeddings PATH_TO_FIXED_EMBEDDINGS.json
```

Analysis requires 360 complete generation outputs, Gate 1, reviewed semantic
mapping/template groups and the prespecified embedding export. It creates a
content-addressed `analyses/<hash>/` snapshot containing inputs, code/dependency
hashes, original propositions, family/canonical representations, exclusions,
out-of-fold predictions, correlations, figures and
`UTILITY_FEATURE_VALIDATION_REPORT.md`.

- **Interpretation:** sufficiently common family indicators versus utilities,
  with Spearman correlations, group bootstrap intervals, equal-size block
  permutation p-values and BH correction within each prompt. All are exploratory.
- **Prediction:** identical frozen five-fold template splits for the mean,
  pretrained embeddings and separate P0/P1/P2 family models. Standardization,
  rare-column filtering and selection over Ridge α ∈ {0.1, 1, 10, 100} happen
  within training folds. Inner grouped MAE selects α. Outputs include OOF
  Spearman/MAE/R², fold variation and grouped paired MAE comparisons.
- **Exploration:** standardized PCA fitted without utility labels, explained
  variance, positive/negative loadings and post-fit descriptive utility
  correlations. Rare/constant columns are excluded; insufficient rank is reported.

The four standalone figures compare actual prompt propositions, family
associations, held-out prediction and semantic PCA. Publication exports include
PNG at 220 DPI plus SVG/PDF. No PCA rotation or prompt selection optimizes test
utility correlations. The report discloses shared model lineage, estimated-utility
uncertainty limits, transductive grouping and fixed-prediction bootstrap limits.

Negative results lead to stop/revise, not automatic scaling to all 510 outcomes.
An implementation/demo success is not a scientific result.
