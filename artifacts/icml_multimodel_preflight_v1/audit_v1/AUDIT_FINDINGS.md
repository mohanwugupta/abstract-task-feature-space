# Pre-spend audit — 2026-12-03

**Overall: FAIL / DO NOT SPEND.** The historical data and frozen numeric replay pass. Absolute source-category prediction fails readiness; historical analysis source versioning has gaps. The target-model backend, exact model locks, licenses and measured hardware envelope are not established. This is an audit deliverable, not the full multi-model implementation.

Research baseline: `codex/luna-pairwise-cross-encoder-code-v1` at `f81737358cb173eed7fe4a9c3afe671fd1cd2d01`; isolated audit branch `codex/icml-multimodel-preflight-audit-v1`. Data are supplied explicitly from the older data-bearing checkout; the collector/generation modules match, but several historical analysis modules are untracked and absent from the published baseline. Exact named audited sources are hashed and archived in `historical_source_snapshot`; full historical source closure is not established. No fetch, pull or push was performed.

| Check | Result | Severity | Evidence | Finding |
|---|---|---|---|---|
| Canonical source/factorial cohorts | PASS | none | model_agnostic_dataset/input_manifest.json; TEXT_AUDIT.json | 510+400 exact rosters;9510/1000 edges;600 factorial; no cohort edits |
| Observed source raw-response reconstruction | PASS | none | LUNA_REPLAY_REPORT.json | 190190 train and 19999 reserved; pseudolabel rejection |
| Factorial raw receipts | PASS | none | FACTORIAL_RECEIPT_AUDIT.json | 11988 valid of12000; missing 12 preserved |
| Frozen R0/R1/R2 inference and metrics | PASS | none | LUNA_REPLAY_REPORT.json | 18 population/representation totals; metric error<1e-10 |
| Split/scaler leakage protection | PASS | none | FIT_MEMBERSHIP_AUDIT.csv | five shared folds; training-only transforms;203both and 797one |
| Original common representation coverage | PASS | none | REPRESENTATION_AUDIT.json | 910x768 each; occurrence pooling replay; stored zero truncation; no new encoder execution |
| Feature/stimulus prospective independence | FAIL | scientific disclosure | REPRESENTATION_AUDIT.json | prior Luna feature selection and factorial errors viewed; cannot claim novel prospective stimuli |
| Historical analysis source versioning | FAIL | reproducibility release gap | SOURCE_CODE_AND_INFRA_AUDIT.json | five named analysis modules are untracked and absent from latest published baseline; hashed snapshots preserved; audit reruns use explicit asset root |
| Source sample-efficiency audit | PASS | qualified | learning_curves/DESIGN_SELECTION.json | 750 fits, fixed penalty,2seed refits,999 category resamples; K3/full edges conditional |
| Absolute source category prediction | FAIL | blocks design acceptance | CURVE_NEGATIVE_RESULT_VERIFICATION.json; learning_curves/CURVES.csv | fixed .01 K10 losses 1.084/.924/.970 all worse than chance .693; K economy does not establish predictive adequacy |
| Neutral graph numerical coverage | PASS | qualified | GRAPH_COVERAGE.csv | Bconnected 510, degree 37-38,461/465category cells; simulations support provisional choice |
| Neutral graph Luna behavioral validation | UNVERIFIED | launch design risk | GRAPH_AUDIT.json | only 655 B edges observed; no invented Luna choices; A learning curves do not validate B |
| Exact original adaptive-design simulation | UNVERIFIED | secondary sensitivity | GRAPH_SIMULATIONS.csv | Cis declared BT low-difference/degree proxy, not original Thurstonian sampling |
| Backend transport portability | FAIL | blocks spending | BACKEND_COMPATIBILITY.md | Responses source cannot dispatch to vLLM; live client intentionally absent |
| Offline synthetic fixtures and linear parity | PASS | none | BACKEND_FIXTURES.json | six target fixtures; parser/training/eval; batch/permutation/order reversal |
| Real target chat/template/format compatibility | UNVERIFIED | blocks spending | BACKEND_COMPATIBILITY.md | no real target tokenizer or weights loaded; pilot required |
| Checkpoint revisions/licenses and panel selection | UNVERIFIED | blocks spending | MODEL_DIVERSITY_SHORTLIST.csv | ten slots across 7families; exact repositories/SHA/licenses not selected |
| Actual GPU throughput/context fit/storage prices | UNVERIFIED | blocks spending | RUNPOD_BUDGET_MATRIX.csv | tokenized real prompt proxy and assumed envelopes; no provider quote |
| Current remote infrastructure policy freshness | UNVERIFIED | prelaunch required | luna_pairwise_cross_encoder/infra_snapshot/VERIFIED_REF.json; SOURCE_CODE_AND_INFRA_AUDIT.json | pinned 4cde20f snapshot; no remote fetch in this audit |
| Fresh-process independent reconstruction | PASS | qualified | CLEAN_REPLAY_CHECK.json | isolated interpreter on cached existing Pixi environment; no fresh dependency installation or encoder execution |
| Study/pilot authorization | FAIL | stop rule | METHODS_SPEC.lock.json | no paid authorization requested or used; audit acceptance is not spending permission |

The prospective-independence failure is a limitation to disclose, not a request to edit the old corpus. It does not invalidate exact historical reproduction. New target labels would be newly measured under a frozen exploratory stimulus bank. No claim about internal causal representations follows.

`IMPLEMENTATION_REQUIREMENTS.md` contains the concrete remaining work and acceptance gates. All historical datasets, fitted models and predictions remain unchanged.

## Independent historical replay

| Model | Known 1,000 | Category 1,000 | Both unseen 203 | One unseen 797 | Factorial 600 | Tradeoffs 100 |
|---|---:|---:|---:|---:|---:|---:|
| R0 | 0.25591 | 0.56436 | 0.71181 | 0.52681 | 0.70632 | 0.67813 |
| R1 | 0.25747 | 0.54395 | 0.67815 | 0.50978 | 0.93638 | 0.91303 |
| R2 | 0.25513 | 0.52272 | 0.66029 | 0.48768 | 0.85510 | 0.74417 |

These are valid-judgment conditional log losses; lower is better and chance=0.693147. R1 beating R0 relatively on one slice does not establish useful absolute factorial prediction. Historical equal-order marginal metrics remain separately labeled in the replay CSV. No new model selection used these test results.
