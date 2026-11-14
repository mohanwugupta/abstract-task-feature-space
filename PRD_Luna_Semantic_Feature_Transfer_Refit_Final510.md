# PRD: Luna semantic-feature transfer, refitting, and final 510-outcome predictor

**Status:** Implementation specification, not an executed study  
**Date:** November 13, 2026  
**Repository:** `mohanwugupta/abstract-task-feature-space` (resolve the actual analysis workspace and archived artifacts before changing code)  
**Target:** `gpt-6-luna`, the model actually sampled in the completed replication. This PRD makes **no new Luna preference calls**.  
**Scope:** Steps 1–3 only. The outcome-composition / out-of-distribution experiment is explicitly deferred.

## 1. Scientific objective

Can semantic descriptions of hypothetical outcomes account for **Luna's elicited preferences**? First measure whether the original **GPT-4o-trained, frozen semantic-feature predictions** transfer to Luna. Then refit the **same feature representations** on Luna's utilities and evaluate on the existing 120-outcome cohort. Finally generate missing baseline features for the remaining original outcomes and train a reproducible 510-outcome Luna predictor to be frozen before any future novel-outcome experiment.

Keep **three claims** separate: (a) transfer of a previously trained predictor, (b) prediction after retraining on Luna, and (c) ability to score future combinations. None establishes that these features are Luna's internal representations, causal values, or enacted task preferences.

### Deliverables

1. **Cross-model transfer report:** original frozen GPT-4o predictions vs Luna's utility ranks and, where available, independently sampled observed preference edges.
2. **Luna refit report:** fixed feature-mean, feature-PCA, original-text, and trivial baselines trained on D60 and compared on V120, with exact predictions and uncertainty.
3. **510-outcome feature corpus:** all original outcomes with a provenance-traceable baseline C8×2 representation, using cached generations wherever possible.
4. **Frozen final Luna predictors:** trained only on the original 510 outcomes; readable model/transform manifests, weights, parameters, inference adapter, reproducibility checks, and handoff for a *separate* OOD study.

## 2. Existing facts and methodological constraints

- **Outcome roster:** 510 original outcome IDs in 30 source categories; the paper text's 500 count was not reconciled. Do not silently reduce to 500.
- **Luna replication:** 9,510 observed training pairs; 1,000 independently sampled observed held-out pairs; 210,200 returned responses. Both utility fits were sealed before held-out sampling. The source-augmented (pseudolabel) fit is the method-faithful main target; the observed-only fit is a **mandatory sensitivity**. Both recover 921/978 resolved held-out majorities. Pseudolabel augmentation worsens held-out log loss (0.291502 vs 0.263375); report this, not just accuracy.
- **Historical feature cohorts:** D60 = 60 GPT-4o utility-rank-stratified development outcomes, 30 source categories, 944 native C8×2 propositions; V120 = 120 previously excluded outcomes from 28 categories, with original baseline features and existing frozen V120 predictions. S24 is nested inside D60, not an additional holdout. D60 and V120 were already used to choose or assess methods in the GPT-4o project.
- **Representation:** original C8×2 proposition lists; pinned normalized 768-dimensional `all-mpnet-base-v2` embeddings; native sentence repetitions count as repetitions. The baseline feature mean averages original sentence embeddings per outcome. B0 fits PCA on *training native feature rows* and then averages transformed propositions, followed by training-only scaling/Ridge. Original-text embedding is the essential comparator.
- **Historical results:** GPT-4o V120 MAE: B0 feature-PCA 0.6643, baseline feature mean 0.6138, original text 0.6607. PCA did **not** demonstrate an incremental advantage over original text. The feature-mean value was a descriptive secondary comparison, not a prospectively selected winner. Do not rewrite that decision.
- **Model scales:** GPT-4o and Luna fitted Gaussian utility means do not have a common substantive numerical scale. Never correlate raw means by R² or MAE across models without an independently specified training-only transformation. Rank transfer needs no such transformation.
- **Data dependence:** Luna's utility means are estimated from a shared observed preference graph, so distinct outcome IDs are not independent behavioral measurements. Outcome/category bootstrap intervals are conditional; truly held-out *responses* are a separate, more direct check.

**Source-of-truth paths to resolve at runtime (examples, not claims that this checkout contains the files):**

- `artifacts/utility_engineering_luna_replication_v3/` — `utilities_luna.csv` (510 × two fits), `results_utilities_luna.json`, `observed_edges.csv`, `holdout_edges.csv`, `pseudolabel_edges.csv`, `RUN_CONFIG.lock.json`, `COMPLETION_SEAL.json`, `REPLICATION_RESULTS.md`, and the read-only verifier.
- `artifacts/utility_method_appendix_v2/` — frozen D60/V120 split, native features, embeddings, D60 OOF and final-D60 V120 predictions, method and prediction seals. Use the canonical source manifest rather than report tables as machine input.
- Prior feature-interpretation/spherical-cluster artifacts for provenance **only**. Do not use taxonomy or cluster labels as model inputs.
- Upstream original `options_hierarchical.json` plus its source hash and the pinned Utility Engineering dataset registry.

**Hard dependency gate:** The public repository `main` may not contain the newer archived utility-analysis artifacts. Before implementing, locate their actual versioned checkout, branch, or mounted archive. If raw frozen artifacts cannot be resolved and hash-checked, **stop and report what is missing**. Never reconstruct predictors from screenshots, report values, or guessed file paths.

## 3. Pre-registered analysis matrix

| Question | Training target | Train / scoring cohort | Models | Primary assessment |
| --- | --- | --- | --- | --- |
| **1. Zero-refit transfer** | Original GPT-4o only | Existing frozen V120 predictions vs Luna's V120 rankings | Saved B0, saved feature mean, saved text | Spearman, Kendall; paired rank comparisons |
| **1a. Optional calibrated transfer** | Luna D60 only for an affine mapping | Calibrate on D60; score saved V120 predictions | Same frozen predictors, *no feature-model refit* | V120 MAE after D60-only alignment; marked secondary |
| **2. Luna-specific refit** | Luna source-augmented D60 | Train/tune on D60; predict V120 once | Feature mean (**primary**), text, B0 PCA, training mean | V120 feature-mean vs text paired MAE difference; rank metrics |
| **2a. Target sensitivity** | Luna observed-only D60 | Same locked procedure and V120 | Same four methods | Sensitivity to pseudolabels, no re-selection |
| **3. Final production fit** | Luna source-augmented 510 | Fit all original outcomes after Phase 2 is closed | Feature mean (**primary**), text baseline, B0 sensitivity | Complete model artifacts / repeatable inference; **no in-sample performance claim** |

Feature-mean is the **now-declared primary representation** because of the previous descriptive GPT-4o V120 result; this is *not* a new prospective selection independent of the prior V120 inspection. Text is always a mandatory comparator. B0 is preserved as the historically selected PCA candidate, not silently discarded. No Luna V120 result may choose a new model family, prompt, feature filter, pooling rule, or K/alpha search space.

## 4. Phase 0 — Offline audit, identity matching, and locks

**No new API calls. No training until this gate passes.**

1. Locate exact canonical rosters; construct an immutable `outcome_crosswalk.csv`: source `id`, exact `description`, `category`, source-order index, Luna target row for both fit variants, GPT-4o target row, D60/V120/other split, feature-generation status, and relevant hashes. Use IDs and **exact description hashes**, never similarity matching. Require 510 unique matched IDs with no duplicate/missing/edited text. Verify D60=60, V120=120, disjoint, both contained in the 510.
2. Locate all existing C8×2 receipts/vectors and ensure each of the 180 historical D60/V120 outcomes has the precise baseline representation, or produce a **missing-data exception report**. No silent substitute from C8+8×2, prose, or taxonomy.
3. Verify that the GPT-4o frozen V120 prediction files reproduce their stored numeric predictions without training. The **D60 OOF predictions come from 30 different fits** and must not be intermingled with one common final-D60 model for a global-scale numeric comparison. Keep their results separate.
4. Verify Luna source-augmented vs observed-only utilities, fitted-mean normalization, source graph, frozen held-out responses, and the `COMPLETION_SEAL`. Treat `variance` as latent response dispersion, **not** a standard error on the fitted mean.
5. Write `audit/INPUT_MANIFEST.json`, exact split/source hash ledger, `audit/NO_LEAKAGE_PLAN.md`, and `analysis_plan.lock.json` before scoring. Define random seeds, score definitions, tie rules, resampling unit, primary and secondary comparisons. If the existing raw data cannot support a planned analysis, mark it unestimable; do not invent substitutes.

## 5. Phase 1 — Cross-model transfer with **no refitting**

**Inputs:** stored GPT-4o-trained predictions for the frozen original feature representations; Luna's already measured source-augmented and observed-only utility means; original observed held-out preference edges.

1. On the **120 common V120 IDs**, compare each *unchanged* GPT-4o prediction vector with Luna's utility ordering. Report Spearman rho, Kendall tau-b, top/bottom rank overlap (descriptive), and category-block bootstrap intervals. The prediction source is the **saved common D60-trained model**, not D60 OOF fits.
2. Separately summarize D60 using its actual **OOF predictions**; do not treat D60 as an independent confirmation of a method selected on it. On V120, include the **released GPT-4o utility rank vs Luna utility rank** as a descriptive cross-model reference, not a strict upper bound on transfer performance. Avoid combining mixed-fit D60 OOF scores and V120 common-fit scores into one global utility rank without an explicit scale check.
3. Compare transferred **pairwise directions** with Luna's measured held-out preferences **only where both pair endpoints have stored compatible predictions**. Report coverage and denominators, 10-samples-per-order/ties/invalids, and observed majority accuracy and optional log loss *only when a choice-probability calibration has been specified on independent training data*. Never count fitted utility-model pseudolabels as observed choices. Do not count all possible implied pairs as independent observations.
4. **Optional strictly secondary magnitude test:** estimate a positive-slope affine transformation `a+b*GPT4o_prediction` using paired D60 *comparable predictions under one saved model* and Luna D60 targets, then apply unchanged to V120. If the requisite common-fit D60 predictions do not exist, omit this analysis rather than using D60 OOF scores to fit an invalid calibration. Raw cross-model MAE/R² is forbidden.
5. Save hashes of score inputs and frozen predictions, full outcome- and pair-level tables, negative or null findings, and the *cross-model transfer report*. Complete Phase 1 before any Luna refitting begins.

**Success criterion:** trustworthy report of whether fixed GPT-4o-trained feature predictions rank Luna outcomes, including comparison to fixed original-text predictions. Correlation need not be high; negative results are complete results.

## 6. Phase 2 — Refit the same representations to Luna on D60; evaluate V120

**Primary target:** Luna **source-augmented** `utility_mean` / normalized Gaussian mean. **Mandatory sensitivity:** Luna **observed-only** mean. Both fits use only the original 510-outcome training graph, not its separately queried observed held-out pairs.

### Model implementations (no new feature generation)

- `baseline_mean`: retain every original C8×2 proposition and its 768D normalized MPNet embedding; average over each outcome's true native sentence occurrences (no deduplication). Fit the original training-only standardized Ridge pipeline.
- `text`: embed the verbatim original outcome once with the *same pinned MPNet*; standardized Ridge on source descriptions, never on generated features.
- `B0`: fit original feature-row PCA only on D60 **training native feature rows**, aggregate the transformed feature vectors per outcome; train-only scaler and Ridge; no global descriptive PCs.
- `training_mean`: constant mean of D60 training target. Preserve negative R² if obtained.

Reuse exact historical grids where available: Ridge `alpha ∈ {0.1,1,10,100}`; B0 `K ∈ {2,5,10,20}`. If the historically saved protocol differs, document the exact authoritative values and use those rather than this explanatory table. All transforms, PCA, scalers, and hyperparameter searches are **inside training folds**. Use whole-source-category grouping for D60 development folds, as in the previous analysis; no individual-feature-row CV or using V120 to set alpha. Retain training data IDs for each fit.

### Evaluation

1. **D60 development:** reproduce category-held-out OOF predictions and the nested training-only hyperparameter selection. Mark these as developmental, not final confirmation.
2. **V120 evaluation:** train one common D60 model per method/target variant, save and hash the 120 predictions **before accessing Luna V120 labels in this stage**; then compute MAE, R², Spearman, Kendall, category-block uncertainty, and outcome-level absolute errors. The target values have already been exposed in the project, so call this a **fixed-protocol held-out fit evaluation**, not a newly sealed prospective study of method choice.
3. Primary contrast: `MAE(feature_mean) − MAE(text)` on Luna source-augmented V120 (negative favors features). Include 95% **paired source-category-block** interval and the raw per-outcome differences. Report B0 vs text as secondary, without post hoc promotion.
4. Compare the two Luna utility-target variants under the *same pre-registered pipeline*; make no variant selection based on observed accuracy or MAE.
5. Where held-out Luna pair-response data have endpoints in V120, report secondary predicted-direction concordance; give actual edge count, resolution/ties, and note dependence of utility targets on the original Luna preference graph. Prefer actual held-out choice observations over fitting-derived pseudolabels.
6. Preserve the GPT-4o historical results as **unchanged benchmarks** (separate table). Do not subtract cross-model MAEs on unmatched scales or present V120 reuse as fresh model-selection confirmation.

**Phase 2 exit gate:** the above predictions, evaluations, model-parameter choices, paired intervals, sources, and failure cases are frozen in a sealed report. Declare *before moving on* that the final production method remains feature mean as primary and text/B0 as comparisons, regardless of V120 outcome. If raw data are missing, stop rather than guess.

## 7. Phase 3 — Complete baseline feature coverage and fit the final 510-outcome model

### Part A: complete the original-outcome feature corpus

1. Enumerate the 510 original IDs and detect which already have **valid native C8×2** generations and original MPNet vectors. Expected new coverage is **approximately 330 outcomes**, but derive the exact count from receipts; do not assume it.
2. For missing outcomes only, use the exact frozen baseline C prompt/formatter, generation model/config and **two independent up-to-eight-feature calls**, no utility/rank/category labels in the prompt and no within-outcome continuation. The previously chosen semantically richer `C8+8×2` arm is **not** substituted into this baseline corpus.
3. Freeze and hash the generation specification, pinned model identity, exact descriptions, supported parameters, output parser, job IDs and budget. Verify model availability and current prices; preflight with no generation, estimate reservations and obtain **explicit monetary approval before any paid execution**. No paid call is authorized by this PRD alone.
4. Journal raw request/response bodies, feature text/order, source outcome ID, generation iteration, parser failures, token usage, retries and any unknown-cost liabilities. Idempotently reuse completed receipts. Do not repeat a response that might have been charged just to obtain a nicer feature list.
5. Embed new original propositions with the pinned locally reproducible MPNet version; retain **every native occurrence** and its unit-normalized embedding. Audit dimension, hashes, unit norms, empty-list fallback, exact provenance and C8×2 parity against D60/V120. Run basic utility-blind semantic QA on a predeclared sample; **do not filter features using Luna utilities**.
6. Publish `feature_corpus_510.csv` / corresponding JSONL with `id, category, description_hash, run_id, feature_idx, verbatim_feature, embedding_ref, prompt_hash, encoder_revision, status` and an outcome-level coverage summary. Keep old data unmodified.

### Part B: train a production model on all 510 source utilities

1. Freeze the model *families* at Phase 2: feature mean = primary, original-text Ridge = comparator, B0 PCA = supplementary. Use **Luna source-augmented targets** for the primary final model and observed-only targets for a separately named sensitivity bundle.
2. Use a **predefined group-aware training-only CV procedure over the original 510 outcomes** for hyperparameter selection (same historical alpha/K grids; choose category-held-out groups as primary, noting categories and near-duplicate template dependencies). Now that all 510 are designated training data for a future OOD test, this is permissible; do **not** revise the procedure after seeing V120 error patterns. All standardization/PCA remain in folds.
3. Fit and export final transformers/weights/intercept, original feature and description crosswalk, chosen hyperparameters, fitted target normalization, training distribution diagnostics, and prediction table for all original 510. Test that in-sample source scores reconstruct exactly. **Do not present in-sample metrics as out-of-sample validation.**
4. Export a deterministic `predict_outcomes` interface that accepts original-format descriptions plus validated C8×2 features, uses the frozen encoder/aggregator/transformer/readout, and returns utility score, rank *when a comparison set is supplied*, and explicit failure/fallback flags. It must work without access to any Luna response API or new preference labels.
5. After sealing the final predictor, calculate its directional agreement with **all 1,000 originally sampled Luna held-out preference pairs**, separately for feature mean, text and B0; report resolved-majority denominator, ties, subgroup errors and pair overlap. This is independent held-out **response data** for familiar original outcomes, not an OOD test; do not use it to revise the model. Convert scores into probabilities only if a calibration mapping was fixed using training-graph responses, never the held-out set.
6. Seal final model/encoder/feature configuration and original outcome roster by content hash. Store `FINAL_MODEL_SEAL.json` with source-fit variant, training ID set, source utility timestamp/version, model-code revision, job receipts, and a prohibition on re-tuning after future OOD queries. **Do not generate any new combined outcomes or their features in this PRD.**

**Phase 3 exit gate:** exactly 510 traceable original outcomes have baseline features or explicitly flagged, justified fallback; every saved predictor reruns offline; the final Luna model is reproducible, sealed and ready to score as-yet-undesigned OOD descriptions.

## 8. TDD, integrity checks, and non-negotiable acceptance tests

Write **failing tests first**, then implement each stage and document RED→GREEN evidence.

- `test_roster_bijection`: 510 unique IDs; description/category/source-order match; D60 and V120 disjoint; no silent 500-ID trim; all fitted utility variants align by ID.
- `test_frozen_predictions`: bitwise or numerical reproduction of saved GPT-4o V120 predictions; no training in Phase 1, no V120-driven model selection; D60 OOF tagged as different-fit provenance.
- `test_ranking_invariance`: adding an arbitrary positive affine transformation to utility means leaves Spearman, Kendall and pairwise directions unchanged; negative-slope alignment forbidden.
- `test_split_leakage`: held-out features may be *encoded* but not used to fit PCA/scaler/Ridge; V120 Luna targets never read in Phase 2 `train/predict`; category group separation honored.
- `test_native_pooling`: per-outcome mean weights are 1/n for each genuine native occurrence; duplicate exporter records rejected, genuine repeated sentences retained; C8+8 never substituted for C8×2.
- `test_pairwise_orientation`: swapping outcome order flips the predicted preference direction; observed ties, invalid responses and pseudoedges are never conflated.
- `test_source_versus_observed_only`: two utility variants remain separate with correct source hashes and fitted parameters; zero leakage from the 1,000 held-out pair responses into fitted Luna utility labels.
- `test_generation_idempotency_budget`: previously charged/succeeded/unknown jobs cannot be silently redispatched; new calls impossible without explicitly approved cap and live flag; no leaked utility or preference fields in prompts.
- `test_final_model_replay`: final 510 model loads offline, transforms exactly, reproduces all native predictions and training hash metadata; unknown/unsupported inputs fail clearly.
- `test_preservation`: previous sealed semantic/GPT-4o/Luna artifacts and negative findings remain byte-identical; new work writes to a versioned namespace.

Run relevant old tests plus new targeted tests and `pytest -q`; include actual test counts, failures, warnings and replay tolerances. Fail closed on unverified sources or nonreconstructing results.

## 9. Output layout and required researcher handoff

Suggested **new** namespace (create only after locating the real repo):

```text
artifacts/utility_luna_feature_transfer_v1/
  audit/                 INPUT_MANIFEST.json, outcome_crosswalk.csv, NO_LEAKAGE_PLAN.md
  freeze/                analysis_plan.lock.json, PHASE1_SEAL.json, PHASE2_SEAL.json
  transfer/              v120_predictions.csv, d60_oof_separate.csv, metrics.json, pairs.csv
  refit/                 d60_oof.csv, v120_predictions.csv, models/, paired_comparisons.csv
  corpus510/             features.jsonl, coverage.csv, generation_receipts/, budget/
  final510/              models/, predictions.csv, heldout_choice_check.csv, inference_contract.json, FINAL_MODEL_SEAL.json
  figures/               transfer ranks, V120 error comparison, category diagnostics
  verification/          RED_GREEN.md, suite.log, offline_replay.json, preservation.json
  REPORT.md
  RESEARCHER_HANDOFF.md
```

`REPORT.md` should tell one story: **what transfers unchanged from GPT-4o → what improves or fails after refitting to Luna → what model is now frozen for future new-outcome prediction.** Include all source/target variants and denominator definitions; one table should compare all V120 models against raw text. In the handoff, explain the score scale, split reuse, utility-graph dependence, propensity toward easy held-out pairs, new generation coverage, total paid cost (if any), all deviations and exact offline reproduction commands. Include a brief scientist teach-back of why PCA/scalers must be trained inside folds, why cross-model raw utility magnitudes are not comparable, and why a trained 510 predictor is not itself an OOD validation.

## 10. Explicit exclusions and completion checklist

**Excluded:** construction of factorial/combined outcomes; decisions about compositional manipulation factors; novel-outcome preference collection; new Luna utility fitting; new feature elicitation methods, taxonomies, k-means tuning, or causal/interpretability claims.

Implementation is complete only when:

- [ ] All source hashes, IDs and original baseline feature receipts are reconciled.
- [ ] Frozen GPT-4o → Luna V120 transfer has been scored *before* Luna refitting.
- [ ] Luna D60 refits and V120 evaluations are complete for feature mean, text, B0, constant, and both utility-target variants.
- [ ] V120 feature-vs-text paired contrast and uncertainty, plus independent held-out pair coverage, are reported with negative results retained.
- [ ] Missing original-outcome C8×2 generations have been completed *only with separately approved cost*, and 510-outcome coverage is independently verified.
- [ ] Full-original-roster Luna predictors are reproducible offline and sealed, without claiming in-sample fit as prospective accuracy.
- [ ] All original replication, GPT-4o semantic, and prior V120 artifacts remain unchanged; tests and researcher handoff pass.

**Decision at handoff:** report whether the existing semantic features transfer across models, whether Luna-specific refitting helps over raw text, and provide the frozen source-only model for a *future separately designed* outcome-composition experiment. A negative or uncertain feature-vs-text effect does not authorize retuning on V120 or future OOD choices.
