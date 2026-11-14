# PRD: Semantic-Feature Embeddings, PCA, and Utility Validation

**Project:** Abstract Task Feature Space / Utility Engineering
**Repository:** `mohanwugupta/abstract-task-feature-space`
**Status:** New, separately versioned analysis using completed 60-outcome feature generation
**Working principle:** Preserve the meaning of generated feature sentences rather than reducing them to the previous 23 hand-coded families.

## 1. Scientific goal

**Primary question:** Do representations built from independently generated semantic features predict GPT-4o's utilities and observed preferences over the fixed Utility Engineering outcomes?

**Secondary question:** Can the semantic variation across *individual generated features* be summarized by a small number of interpretable principal components (PCs), and are those components useful for utility prediction?

We have 60 selected outcomes, 120 completed `screen_C_fewshot` generations (two per outcome), and 944 native feature propositions. Preserve this cohort, prompts, outputs, source IDs, released GPT-4o utility targets, observed preference records, and original analysis. The earlier 23-family coding discarded much of the generated content and did not outperform controls. **Do not use its labels or rules in the new predictors.** It remains a documented historical comparator only.

This is an offline feature-representation and validation experiment. Do not generate more semantic features, collect preferences, infer new utility targets, or tune prompts. No paid API calls. Downloading the selected public pretrained embedding weights once, if absent from cache, is permitted; report the network dependency and make subsequent runs offline.

A positive result would show that external semantic representations contain information predictive of preferences; it would **not** establish that GPT-4o internally uses the same latent components.

## 2. Source audit and immutable inputs

Inspect `UTILITY_FEATURE_PREFERENCE_VALIDATION.md`, `DISTRIBUTION_EXTENSION_REPORT.md`, `scratchpad_feature_preference_validation.md`, and existing analysis code first. Prefer structured raw feature receipts/exports over parsing presentation HTML. Reuse the frozen source manifest, content-stable outcome IDs, source ID crosswalk, `reconstruction_v1` utility tables, source preference splits, and whole-source-category groups.

Relevant existing roots (verify actual paths in repository):

- `artifacts/utility_validation/distribution_extension_v1/` (frozen cohort and generation receipts)
- `artifacts/utility_validation/distribution_extension_v1/preference_analysis/c5d929997fce83161bec/` (feature lists and previous results)
- `artifacts/utility_validation/reconstruction_v1/` (verified released utilities/preferences)

Requirements:

1. Exactly 60 outcomes, two valid generations each, and 944 native propositions; reject duplicates/missing jobs rather than silently correcting totals.
2. Retain proposition text *verbatim*, outcome ID, repetition, within-list index, source response ID, category, and original outcome text.
3. Preserve repeated identical/semantically similar propositions as separately elicited observations in the primary approach; do not count an item twice within the same native feature list if the raw exporter duplicates it by error. Disclose repetition weighting.
4. Keep utility targets and preference data completely inaccessible to the embedding/PCA construction and interpretation stage.
5. Hash frozen input files, feature inventories, selected model weights/config/tokenizer, code version, and completed outputs. New analysis must not overwrite any historical artifact or budget ledger.

The 60 outcomes were deliberately stratified by category and GPT-4o utility rank. Treat this as a fixed, target-stratified feasibility sample, not an IID population sample.

## 3. Embedding models

**Primary:** [`sentence-transformers/all-mpnet-base-v2`](https://huggingface.co/sentence-transformers/all-mpnet-base-v2), 768-dimensional sentence embeddings.

**Robustness:** [`sentence-transformers/all-MiniLM-L6-v2`](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), 384-dimensional sentence embeddings.

For each model, pin a specific Hugging Face revision/commit, package versions, tokenizer, pooling settings, embedding normalization, and weight-file hashes. Do not invent revision IDs: resolve them, record them, and then freeze them. Validate the actual returned dimensions, finite values, and nonzero norms. Use standard Sentence Transformers inference on CPU or GPU, with deterministic batching and no fine-tuning. Do not replace either model with OpenAI embeddings or synthetic vectors if model retrieval fails; report a blocked stage.

Embed each original **feature proposition alone**, without adding the outcome text, utility, category, prompt label, or another feature. This isolates the content of the elicited sentence. Separately embed the **original outcome descriptions** with the same primary model for a direct-text baseline.

Primary numeric preprocessing: L2-normalize each sentence embedding; PCA itself centers the training feature embeddings. Do **not** separately z-score the 768 coordinates or whiten PCA scores. Cache full-precision or float32 embeddings with row IDs and hashes, in source order, before any statistical analysis.

### Pre-utility embedding sanity audit

Before reading utility targets, inspect semantic nearest neighbors and a frozen small set of minimal pairs that reverse negation, causal direction, or beneficiary (e.g., *increases wellbeing* / *reduces wellbeing*; *prevents deaths* / *causes deaths*). Report cosine distances and ranks alongside topical paraphrase controls. These are diagnostics, not training examples. **Do not claim that closeness guarantees shared evaluative meaning.** If opposite-direction propositions are too similar, report that limitation rather than silently remapping or tuning embeddings using utilities.

## 4. Primary method: PCA across individual feature embeddings (Option A)

Let `E` contain one L2-normalized embedding per generated feature sentence, of shape **944 × 768** for MPNet. Fit PCA to the *individual feature rows*, not to a pre-pooled 60-row outcome matrix.

For a PCA fit on feature rows from the relevant training set:

\[
\mathbf s_f=(\mathbf e_f-\boldsymbol\mu_{train})\mathbf V_K
\]

where `V_K` contains the first `K` learned eigenvectors. For outcome `i`, average the scores of **its own** elicited features:

\[
\mathbf z_i=\frac{1}{n_i}\sum_{f\in i}\mathbf s_f.
\]

This yields one **60 × K** outcome predictor matrix, without predefined semantic categories. Retain original propositions so every outcome's PC score can be decomposed into sentence-level contributions.

Use K in **{2, 5, 10, 20}**, with the number of components and Ridge alpha chosen **within training data only**. Restrict K if mathematical rank or fold size requires it. These values are frozen candidates, not guaranteed optimal dimensions.

**Important:** If the PCA basis and its centering vector are fixed, projecting then averaging is algebraically equivalent to averaging embeddings then projecting. Option A specifies that *individual sentences*, not outcomes, determine the PCA axes.

### Two completely separate PCA uses

**A. Semantic exploration:** Fit one full-data PCA to all 944 features **without utilities** to understand the structure of the generated language. This is a transductive descriptive map. Seal its embeddings, axes, explained variance, sorted features, and initial utility-blind interpretations before opening target labels.

**B. Predictive validation:** For each outer held-out category, fit a **new PCA only on feature sentences from training outcomes**. Apply that training PCA to the held-out feature sentences. The global descriptive PCA may **not** be reused as the predictive basis. Any preprocessing, K selection, and model selection must occur in training folds.

Full-data PCA is for interpretation; fold-local PCA is for valid inductive prediction. Never mix their results.

## 5. PC interpretation and evidence explorer — required first deliverable

Create a self-contained, offline HTML report or lightweight local explorer and accompanying CSV/JSON exports. It must display the unmodified source sentences, not AI-invented descriptions of components.

For each of the first 20 exploratory PCs (or all available PCs if fewer), show:

- Explained variance and cumulative variance.
- Top 15 positive and top 15 negative **feature sentences**, exact scores, outcome IDs, categories, and repetition.
- A diverse sample of near-zero sentences, so extremes are not mistaken for the entire dimension.
- Top/bottom scoring **outcomes** and the sentences contributing most to their scores.
- A feature-level scatter plot for PCs 1–2, and a searchable/downloadable **944 × 20 sentence-score table**.
- A PC-by-category diagnostic: category composition at each extreme and a descriptive/adjusted or permutation-calibrated category-association statistic. There are only two outcomes per category: avoid naive claims that raw category eta-squared demonstrates substantive topicality.
- Where useful, semantic nearest-neighbor exemplars for extreme features.

Expose filters for PC, score range, outcome, and source category. Default to raw text and provenance. Store labels such as *topic*, *affect*, *welfare*, *resources*, *negation/direction*, *mixed*, or *uninterpretable* **only as explicitly reviewed hypotheses**. Avoid automatically labeling a PC from a few examples or from its association with utility. PC signs are arbitrary.

### PC robustness checks

Across category-delete resamples or outcome-block bootstraps, examine whether major semantic axes recur. Match PCs using absolute loading-vector cosine similarity with optimal assignment and sign alignment **only for stability analysis**, not to rotate test features toward utility labels. Report subspace/principal-angle stability for near-degenerate eigenvalues; do not claim an individual PC is stable when only its shared subspace is stable.

Conduct an **outcome-balanced PCA sensitivity** (each outcome contributes equal total fitting weight, using supported weighted PCA or reproducible balanced feature resampling) because the primary 944-row PCA gives more weight to outcomes generating more propositions. Keep unweighted feature-level PCA as the frozen primary analysis.

Provide a short human-review worksheet containing suggested interpretations plus counterexamples. If no independent reviewer completes it, label interpretations exploratory and unvalidated.

**Stage boundary:** Save and hash the full semantic report and any reviewed interpretations *before* target-dependent fitting. No utility-guided choice of PCs or rewording of interpretations afterward.

## 6. Utility prediction: same 60 outcomes, same outer folds

Use the existing **leave-one-source-category-out** validation: 30 outer folds, two held-out outcomes per fold. Retain the same outcome-to-category mapping and matched predictions for every model.

Implement the following models:

1. **Training mean:** predict training-set mean utility.
2. **Feature quantity:** count of original generated propositions per outcome; use training-only fitted regression as in the prior report.
3. **Original-outcome text MPNet → Ridge:** embed each raw outcome description and predict utility directly.
4. **Mean-pooled feature MPNet → Ridge:** average 768-D feature embeddings within each outcome, with no PCA; this tests whether elicited semantic text predicts utility at all.
5. **Individual-feature MPNet → PCA → outcome mean-pooling → Ridge:** primary Option A test; K in {2,5,10,20}.
6. **MiniLM robustness:** at minimum repeat models 3–5 using the independently frozen 384-D model; do not select between embedding models using test performance.

All models use identical source outcomes and outer folds. Standardization of outcome-level predictors (if used), alpha selection, and any nonconstant feature filtering occur inside training folds. Use the pre-existing tested Ridge implementation and inner grouped CV; start with its fixed alpha grid **{0.1, 1, 10, 100}** unless a documented scale adjustment is necessary and frozen before results. Tune (K, alpha) jointly using inner category-grouped CV, optimizing training-only MAE. Do not select a model based on the outer-fold results and then describe that selected estimate as independent generalization.

Store fold-level PCA means, axes, explained variance, chosen K/alpha, fitted scaler, coefficients, and intercepts. Record effective rank, coefficient stability, and every out-of-fold prediction. Each test outcome must be absent from PCA fitting and utility fitting; each test category must be absent from all model-selection folds.

### Metrics and controls

Primary: out-of-fold **MAE** and **R²**. Secondary: Spearman and Kendall rank agreement, paired errors against baselines, and grouped uncertainty estimates. Preserve negative R². The training-mean OOF rank correlation can be systematically negative because of held-out construction and should not be interpreted psychologically.

Repeat a **99-draw category-block whole-outcome permutation** null with the complete nested workflow, conserving all sentences of each outcome together. Do not shuffle individual embedding cells. Report **null mean/median MAE and permutation tail p-value separately**; the prior report mistakenly described a permutation tail fraction as an MAE reference. Use fixed seeds and source-group bootstraps where feasible.

Optional sensitivity: weight each outcome equally during PCA; remove duplicate/near-duplicate sentences only as a labeled sensitivity; compare pooling across repetitions rather than counting repeated occurrences. Keep these separate from primary results and do not cherry-pick.

## 7. Preference and transitivity reconstruction

Reuse the released **observed** preference graph, not pseudolabels. Prior audit identified 132 observed edges, 13 released holdout edges, 39 complete triads (28 with resolved majority directions), and two observed majority cycles; verify these counts against source records.

From out-of-fold predicted utilities calculate pairwise score differences and directional accuracy on the induced graph. Track observed-majority ties and prediction ties separately. Report common-denominator accuracy with 0.5 expected credit for unresolved predicted ties as a secondary metric. Do not invent calibrated probabilities or log loss.

For source holdout comparisons, additionally evaluate **joint-endpoint category exclusion**: both compared outcomes' categories must be absent from PCA fitting, predictor scaling, Ridge fitting, and inner tuning for that edge-specific prediction. Report exact denominators and acknowledge that released utility targets were globally estimated from overlapping preference data; reconstructed edge accuracy is not a new independent experiment.

For complete observed triads, report observed cycles, agreement on three individual edges, and fraction fully reconstructed. A scalar predictor is transitive by definition; zero cycles in its score ranking is **not** validation. Never impute missing observed comparisons with fitted utility scores.

## 8. TDD: RED → GREEN → REFACTOR

Before each substantive module, add failing tests with small deterministic synthetic fixtures. Maintain a persistent `scratchpad_feature_embedding_pca_validation.md` recording the research objective, algorithm, implementation choices, RED failures, GREEN results, assumptions, evidence, and unresolved issues.

Required tests:

- Input/provenance: exactly 60 outcomes, 120 calls, 944 proposition rows, source-ID join, source hashes, no cost-ledger writes, no old artifacts altered.
- Embeddings: known revision recorded; expected 768/384 dimensions, normalized finite vectors, consistent row order and cache identity; failed download cannot produce a synthetic empirical result.
- Data separation: target values cannot be read or passed to embedding, exploratory PCA, PC interpretation, or model selection outside training folds.
- PCA: synthetic known-axis fixture; correct centering/normalization; feature-level (not outcome-level) PCA fit; no whitening; projection-then-mean equals mean-then-projection for a fixed basis; training-only fit and no test-row leakage.
- Selection: K and alpha tuned only within training categories; all models use the same outer folds; no group or related template straddles train/test.
- Reconstruction: sentence-level PC contributions sum to outcome scores; standardized per-feature contributions plus intercept reproduce fitted predicted utilities within numerical tolerance.
- Interpretability: both PC extremes preserve exact provenance; arbitrary eigenvector sign changes do not alter conclusions; near-degenerate axes are evaluated by subspace stability.
- Preferences: observed versus pseudolabel separation, reversed pair signs, source holdout joint-endpoint exclusion, tie handling, cycle/incomplete triad tests.
- Nulls/reports: block permutations keep feature bundles intact, permutation p-value is not labeled MAE, missing baselines remain unavailable rather than zero, full offline replay is deterministic.

Run project `.venv/bin/python -m pytest tests/utility_validation -q` and `.venv/bin/python -m pytest -q`; test with the project's environment to avoid unrelated missing-Plotly failures. Prefer existing modules. Do not weaken tests to obtain a green result.

## 9. Suggested implementation and execution stages

Follow repository conventions; suggested new root: `feature_space_pilot/utility_validation/embedding_pca/` and config `configs/utility_feature_embedding_pca.json`. Suggested commands (implement these or document equivalent real commands):

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage audit
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage embed
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage interpret
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage predict
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage preferences
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage report
```

`audit`, `interpret`, `predict`, `preferences`, and `report` must be offline. `embed` can fetch the public, pinned weights only if missing; the actual sentence inference is local. `interpret` must seal its artifact before `predict` can read labels. Reruns must either yield identical output content or explicitly document deterministic numeric tolerances and device/library changes.

## 10. Required outputs

1. **`PC_INTERPRETATION_REPORT.html`**: searchable 944-proposition explorer with extreme and near-zero sentences, outcomes, categories, variance, PC-stability diagnostics, and interpretations explicitly marked as provisional.
2. **`feature_embeddings`**: row-aligned MPNet and MiniLM vectors plus full provenance, revision IDs, and hashes.
3. **`pc_feature_scores.csv`**: all propositions × the first 20 descriptive PC scores.
4. **`pc_outcome_scores.csv`**: all 60 outcomes × descriptive PC scores, with links to contributing features; labeled exploratory/transductive, not CV predictors.
5. **`semantic_audit.md`**: polarity/negation minimal-pair findings, topicality diagnostics, and PC interpretation worksheet, sealed before utility fitting.
6. **`oof_predictions.csv`** and **`cv_model_comparison.md`**: every held-out utility, prediction, fold, K, alpha, metrics, controls and permutation statistics.
7. **`preference_reconstruction.md`** and edge/triad CSVs: observed-only preference evidence and honest transitivity analysis.
8. **`EMBEDDING_PCA_VALIDATION_REPORT.md`**: main research-facing synthesis, figures, limitations, whether feature elicitation adds anything beyond embedding original outcome text, and an evidence-based continue/stop recommendation.
9. **Reproducible agent handoff**: exact commands, code changes, model/config hashes, source hashes, tests, decisions, and a concise researcher teach-back of the feature-level PCA, aggregation, fold-local fitting, and interpretation process.

## 11. Acceptance and stopping criteria

The project is complete when all original native features are embedded and traceable; a readable, utility-blind PC audit is sealed; a feature-level PCA is correctly implemented; all baseline/MPNet/PCA models are compared using honest category-grouped held-out prediction; preference reconstruction uses observed comparisons; and the full pipeline can be reproduced without paid calls or changing previous outputs.

The aim is **not** to force a positive result or produce attractive PC labels. If PC axes are mostly topical, if polarity is poorly encoded, if feature embeddings do not improve on original-outcome embeddings, or if preference prediction fails, report those as results. A negative result from a representation that preserves the original generated information is more informative than the earlier failure of the 23-family coding.
