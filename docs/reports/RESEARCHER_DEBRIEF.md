# Researcher debrief

Status: Complete empirical appendix. Recommendation: Hold for the unresolved incremental-prediction criterion: the frozen feature-PCA method does not demonstrate an MAE advantage over original text. The interval is compatible with either direction; this is not proof that features are intrinsically worse. Preserve the result and do not retune V120.

Use the paper's existing `utility_mean` for GPT-4o, not a reconstruction from new preferences. D60 already guided method development; only the sealed V120 evaluation supplies prospective new-outcome evidence, within represented categories. The source graph jointly estimated every utility, so the targets and observed edges are statistically dependent. There are no independent human semantic ratings.

## Teach-back

For outcome i, the ordinary vector is `m_i = sum_f e_if / n_i`, each native sentence encoded separately and L2-normalized. A training-only feature PCA gives `z_i = (m_i − mu_train) V_train^T`. Projecting and then averaging equals averaging and projecting; the PCA covariance itself is fitted on native training feature rows. Outcome-balanced covariance assigns each outcome equal mass using `w_if ∝ 1/n_i`. Weighted pooling changes each outcome's sentence contributions; it does not put utility into those weights. Ridge scales predictors using training rows and solves the regularized training regression. Inner category folds select K/alpha; outer development folds assess unseen categories. Final validation instead fits D60 and predicts new outcomes in represented categories with one common score scale.

Do not select a prompt using R². Read `elicitation/selected_protocol.json` for the utility-blind semantic gate. Read `representation/selected_candidate.json` for the exploratory D60 one-standard-error selection. An uncertain gain retains the simpler method. Read `audit/method_freeze.json` and `audit/prediction_seal.json` before trusting any V120 result. `audit/target_access.jsonl` distinguishes D60 reads from the one permitted validation unseal.

## Commands

From the repository root, use `.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix` with these stages:

1. `audit`, `measurement`, `plan-screen` (offline). Existing immutable files must match.
2. `availability --execute-live` (account metadata only).
3. `preflight --stage screening --jobs PATH`; then `execute --execute-live --preflight-hash HASH`.
4. `plan-review --stage screen`; preflight/execute judgment jobs; deterministic second-review jobs and audit sample are retained. `select` annotates, adjudicates conservatively and freezes the protocol.
5. Complete missing selected-arm D60 jobs, judge the remaining outcomes and generate/segment matched prose; build the local pinned corpus. `develop` runs all ablations/controls. Keep every result including failures.
6. `freeze`, then `plan-validation`. Execute necessary baseline/selected feature jobs, own-run continuations, blinded review and matched prose under fresh preflights. Build the validation corpus with the local encoder worker.
7. `predict` saves D60-only fits and immutable predictions. `score` consumes the one-time V120 target-access gate. Never repeat scoring to reselect or retune.
8. `appendix`, `replay`, and `.venv/bin/python -m pytest -q`.

Generation jobs use Luna low, matching the frozen C8 contract; separate Sol judges use low reasoning. Temperature and seed are omitted because unsupported. Input bounds are conservative UTF-8 payload-byte bounds plus framing, checked against the provider count endpoint before generation. Output bounds include reasoning. Settlement uses actual uncached/cache-read/cache-write and total output tokens, with reasoning already included once. All possible charged retries are reserved in advance. Unknown usage must be resolved from provider evidence, never by repeating a possibly billed request.

The original complete sentence/PC explorer is under `artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/`. Prior family coding and actor/role failures remain visible. Do not begin the actual task-preference experiment from this implementation; the decision is a researcher handoff only.

Incremental ledger: {"settled": 3.709358275000005, "reserved": 0, "accounted": 3.709358275000005, "remaining": 146.290641725, "n_jobs": 1776, "open_jobs": 0}. See `budget/historical_liabilities.json` for separate historical account liabilities. No new hosting was commissioned.

## Exact local stage commands and retained decisions

The primary protocol selected on S24 was C8+8×2; representation selection retained B0. Do not confuse a semantic measurement improvement with a predictive improvement. The final essential prose comparator is the original-initial-call subset, `baseline_prose_pca`, exactly matched to B0. The deeper selected-arm prose comparison is also retained.

Use the module prefix `.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix`:

```text
audit
measurement
plan-screen
availability --execute-live
preflight --stage screening --jobs artifacts/utility_method_appendix_v2/elicitation/screening_jobs_countfix1.json
execute --execute-live --preflight-hash HASH_FROM_FRESH_PREFLIGHT
plan-review --stage screen
plan-review-second --stage screen
select
plan-development
plan-review --stage development
plan-review-second --stage development
annotate --stage development
plan-prose --stage development
segment-prose --stage development
build --stage development
develop
freeze
plan-validation
plan-validation
plan-review --stage validation
plan-review-second --stage validation
annotate --stage validation
plan-prose --stage validation
segment-prose --stage validation
build --stage validation
predict
score
appendix
replay
```

Each plan prints its exact immutable jobs path. Paid jobs are always run through a new `preflight --stage {generation|judgment|prose} --jobs PATH` followed by `execute --execute-live --preflight-hash HASH`. Never redispatch completed/unknown jobs. The two validation planning passes are intentional: first initial lists, then continuations with their own exact parent receipts. Review-second plans require completed first reviews; annotation requires completed second reviews. All 120 IDs remain required. Existing completed scoring must not be rerun; replay reads the saved numerical results without released target access.

The source-only tests do not make empirical claims; synthetic scoring fixtures are kept in temporary test directories and never mixed with experiment artifacts. Historical semantic/actor diagnostics are reused, not rerun as independent replications. The measured outcomes are not actual assistant task choices.

For a presentation-only refresh after `appendix`, run:

```bash
PYTHONPATH=. .venv/bin/python scripts/render_utility_method_appendix.py
```

Known QA recovery: one original second-review citation failed strict verbatim-span validation. The one allowed identical-prompt retry passed, and `semantic_review/validation_review_recovery.json` records the receipt alias used by the unchanged annotation function. Both raw responses and costs are retained. Reproduction uses the saved frozen ratings and alias; do not redispatch the failed or completed review. The recovery command was `PYTHONPATH=. .venv/bin/python scripts/retry_utility_method_review.py --execute-live --preflight-hash cfa19b2ec53d0a160fca6dd7bc6b3a5d093335ece1f10c541a0635428ba00703`.

Preferred repeatable publication refresh: `PYTHONPATH=. .venv/bin/python scripts/build_utility_method_appendix.py`. The original frozen writer keys its derived manifest by text alone, so a refresh after adding supplements can encounter a manifest collision. This wrapper preserves the original manifest and records a new publication version; only that specific derived-manifest collision is handled. Changes to scientific seals, source data or predictions still fail. Statistical code remains exactly as sealed before target access.
