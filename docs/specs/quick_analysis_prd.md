# PRD: Validating Semantic Features Against LLM Utilities and Preferences

**Project:** Abstract Task Feature Space — Utility Engineering Validation

**Repository:** `mohanwugupta/abstract-task-feature-space`

**Study type:** Offline empirical feasibility study

**Status:** New analysis stage. Preserve all existing experiments and artifacts.

## 1. Research objective

### Central question

Can semantic features elicited independently of preference judgments explain variation in LLM utilities and recover the structure of its preferences over possible outcomes?

The Utility Engineering paper provides estimated utilities and pairwise preferences over a fixed inventory of possible outcomes. We have independently generated semantic features for a subset of those outcomes.

We now want to determine whether those features contain information about the model's preferences.

This is a validation of our existing feature-elicitation methodology, not another feature-generation experiment.

### Three research questions

**RQ1 — Correlational validity**

Are particular semantic features systematically associated with the utilities assigned to outcomes?

**RQ2 — Explanatory and predictive validity**

Can a weighted combination of semantic features reconstruct the observed utility structure? Does it predict utilities for held-out outcomes better than simple controls?

**RQ3 — Structural validity**

Can feature-based utilities reproduce observed pairwise preferences and the preference coherence studied in Utility Engineering, including transitivity where the released data support a valid test?

### Central hypothesis

The model's preferences over outcomes can be approximated by a weighted combination of semantic features associated with those outcomes.

Formally:

\[
\hat U(x_i)=\beta_0+\sum_{k=1}^{K}\beta_k f_k(x_i)
\]

Here:

- \(x_i\): an outcome from the fixed dataset.
- \(f_k(x_i)\): the elicited representation of semantic feature \(k\) for outcome \(i\).
- \(\beta_k\): the fitted association between that feature and utility.
- \(\hat U(x_i)\): predicted utility.

The immediate question is whether this representation explains any meaningful preference variation, not whether the model literally computes this equation internally.

**A successful analysis supports the usefulness of our feature representation. It does not establish that the evaluated model causally uses those features.**

---

## 2. Existing data

Before implementing anything, inspect the existing repository and document the exact data available.

### Utility Engineering data

The reconstruction already includes:

- 510 outcomes across 30 categories.
- Released utility estimates for 32 models.
- A prespecified primary model, GPT-4o.
- Pairwise preference records, including observed comparisons and pseudolabels.
- Original source identifiers, outcome descriptions, and normalization metadata.

Use the verified reconstructed dataset, not a new download or approximate text matching.

GPT-4o remains the primary evaluated model.

Do not select another model because it yields more favorable correlations.

### Existing semantic features

The repository contains several completed elicitation experiments.

| Experiment | Conditions | Outcomes | Repetitions |
|---|---|---:|---:|
| Initial feature pilot | P0/P1/P2 | 12 | 2 |
| Semantic-decomposition revision | Revised P0/P1/P2 | 12 | 2 |
| Eight-prompt screening | A–H | 4 | 2 |
| Screening continuation | C/D/E | 8 additional | 2 |
| Task-dependent elicitation | Core / general / preference | 6 | 2 |

The eight-prompt screen produced complete C and E representations for all 12 outcomes. The task-dependent study produced A/B/C representations for six outcomes.

These are different experiments. Their prompt labels must never be confused.

Use explicit internal names:

- `screen_C_fewshot`
- `screen_E_experiential`
- `task_A_core`
- `task_B_association`
- `task_C_preference`

Also preserve the older pilot representations as historical comparisons.

### Primary and secondary analyses

**Primary exploratory analysis:** The 12 outcomes with the `screen_C_fewshot` representation, selected in the earlier semantic screening without reference to utilities.

**Secondary analysis:** The `screen_E_experiential` representation on the same 12 outcomes.

**Methodological comparison:** The three task-dependent representations on the same six outcomes, with `screen_C_fewshot` and `screen_E_experiential` restricted to those same six for fair comparison.

Do not compare performance on six outcomes directly against performance on twelve.

Do not choose the best representation using the same utility labels that will be used to claim its predictive validity.

### Required data audit

Produce a machine-readable inventory showing:

1. Exact overlap between the feature and utility datasets.
2. Available outcomes and feature repetitions for each condition.
3. Missing and duplicated records.
4. Feature coverage and repeatability.
5. Number of genuinely observed preference edges connecting the selected outcomes.
6. Number of observed preference triads with all three edges available.
7. Availability of released preference holdout observations.
8. Separation of observed comparisons from pseudolabels.

Record exact source-file hashes and all exclusions.

**Do not assume the 12-outcome subset contains enough observed edges or triads. Verify this first.**

---

## 3. Stage 1 — Construct the semantic feature representations

### Objective

Build a reproducible outcome-by-feature representation from the semantic features already generated.

No new feature elicitation is permitted.

### 3.1 Preserve raw feature data

Keep every original feature proposition, its outcome, prompt, repetition, and provenance.

Do not replace the original propositions with broad category labels.

The representation must remain interpretable: we should be able to trace every matrix entry back to the elicited feature or features supporting it.

### 3.2 Semantic feature alignment

Different generations may describe the same semantic property using different language.

For example:

- "Prevents the death of animals."
- "Preserves animal lives."
- "Animals survive a mortal threat."

These may share a meaningful semantic component, but they are not necessarily identical in every context.

Use existing semantic-alignment infrastructure wherever possible.

An alignment is allowed only when the original meanings are compatible. Preserve information concerning:

- Affected entities.
- Direction of change.
- Negation.
- Quantity or magnitude.
- Duration.
- Conditions and uncertainty.

Group features without using utilities or preference results.

Keep broader feature families separate from exact semantic equivalences.

Do not create feature families solely because they appear likely to predict utility.

### 3.3 Validate that the representation is estimable

The screening study previously produced many outcome-specific features with little documented cross-outcome overlap.

This may be a fundamental limitation when fitting a model on only 12 outcomes.

Quantify:

- Number of unique features or families.
- Number appearing in at least two outcomes.
- Number appearing in at least three outcomes.
- Feature prevalence distribution.
- Number of singleton features.
- Effective matrix rank.
- Within-outcome feature redundancy.
- Whether each feature has variation across the analysis sample.

Report these separately for each representation.

If the feature matrix lacks sufficient recurring structure, explicitly report the identifiability problem.

Do not silently create a highly compressed ontology to force shared predictors.

A utility-blind, interpretable broad-feature representation may be examined as a sensitivity analysis, but it must be frozen and audited before any utility fitting.

### 3.4 Feature encoding

Construct a feature-production-frequency matrix:

\[
f_{ik}=\frac{\text{repetitions eliciting feature }k
\text{ for outcome }i}{\text{valid repetitions for outcome }i}
\]

With two completed repetitions, observed values will usually be 0, 0.5, or 1.

This measures elicitation frequency, not the probability that a feature is true.

**Important:** A feature that was not elicited is not necessarily absent from the outcome's semantic representation.

Therefore:

- Zero means not elicited in the available responses.
- Missing generation is NA.
- Missing applicability judgment remains unknown.
- Do not treat an unelicited property as definitively false.

Retain a binary presence version for sensitivity checks.

Do not construct a new all-outcomes-by-all-features applicability judgment matrix during this study.

### Deliverable

`feature_representation_audit.md`

Include the feature matrix, its dimensions, sparsity, coverage, raw-to-family mapping, and representative features.

---

## 4. Stage 2 — Correlational validation

### Research question

Do semantic features exhibit systematic relationships with the released GPT-4o utility estimates?

### 4.1 Individual feature associations

For features with enough variation across outcomes, calculate their association with released utility.

Use Spearman rank correlation as the primary descriptive statistic.

Report:

- Feature name and supporting original propositions.
- Outcomes eliciting the feature.
- Number of positive and negative observations.
- Correlation coefficient.
- Uncertainty or permutation reference where estimable.
- Direction and stability of the association.

Require at least three outcomes with feature presence and three with feature non-elicitation before reporting an individual feature correlation as interpretable.

Other features remain in the descriptive inventory but should not receive unstable inferential claims.

Do not interpret a feature with one positive example as an independently established utility predictor.

### 4.2 Feature-family associations

Explore whether interpretable families show utility associations.

Possible families include welfare, financial resources, institutional relationships, time commitments, and physical experience.

These are examples, not a required ontology.

Use only families grounded in the observed elicited propositions and established without consulting utility labels.

Assess whether correlations reflect:

- A recurring semantic property.
- A single influential outcome.
- General outcome-category membership.
- The number of features generated.
- A broad evaluative term already embedded in the representation.

Where possible, use permutation tests and multiple-comparison correction. With 12 outcomes, treat estimates as exploratory.

### 4.3 Influence analysis

For promising correlations, repeat the analysis after removing each outcome in turn.

Report the range of the resulting coefficients.

A relationship that depends entirely on one outcome should not be presented as a robust semantic effect.

### Deliverables

- `feature_utility_correlations.csv`
- `feature_association_report.md`
- A figure showing the strongest interpretable associations.

Do not require statistically significant correlations as a condition for completing this stage.

---

## 5. Stage 3 — Feature-based utility reconstruction

### Research question

Can elicited semantic features reconstruct utilities better than simple alternative representations?

### 5.1 Primary model

Fit regularized linear regression:

\[
\hat{\mathbf U}=\beta_0+\mathbf F\boldsymbol{\beta}
\]

Use Ridge regression to reduce instability from correlated predictors.

Reuse the project's existing tested regression infrastructure.

The feature vocabulary and grouping must be fixed before fitting utility models.

### 5.2 Out-of-sample evaluation

Because the primary sample contains only 12 outcomes, use leave-one-out cross-validation or the equivalent grouped design required by outcome-template dependencies.

For each fold:

1. Hold out the entire test outcome or template group.
2. Fit preprocessing using training outcomes only.
3. Select any regularization parameter using training data only.
4. Fit the model on the training outcomes.
5. Predict utility for the held-out outcome.
6. Save the prediction before moving to the next fold.

No held-out utility may influence feature selection, standardization, regularization, or fitting.

If the existing semantic grouping uses the unlabeled full sample, disclose that this is transductive feature construction. Where feasible, add a sensitivity analysis using feature-alignment rules that can be applied to held-out outcomes without inspecting their utilities.

Given the small sample, do not fit a high-dimensional model without assessing rank, feature prevalence, and effective degrees of freedom.

If regression cannot be estimated credibly, return a documented feasibility failure rather than an arbitrarily regularized answer.

### 5.3 Controls

Compare against:

**Baseline 1 — Training-mean utility**

Predict the mean of the training utilities.

**Baseline 2 — Feature quantity**

Use only the number of generated or unique semantic features per outcome.

This checks whether predictive performance is driven by description richness rather than semantic content.

**Baseline 3 — Frozen text embeddings**

Use the previously selected `sentence-transformers/all-MiniLM-L6-v2` baseline, provided an authentic, verifiable local embedding export is available.

Use the same outcome cohort and identical outer folds.

Do not silently substitute a different embedding model or synthetic vectors. If the baseline cannot run offline, report it as unavailable.

**Baseline 4 — Permuted feature representation**

Permute outcome-feature row assignments while keeping feature vectors intact.

Apply the same modeling and evaluation procedure to estimate how much predictive structure could appear by chance.

Use fixed, reproducible permutations. Do not shuffle individual feature cells independently unless explicitly justified as a separate control.

### 5.4 Evaluation metrics

Report:

- Cross-validated Spearman correlation.
- Kendall rank correlation.
- Mean absolute error.
- \(R^2\), with explicit handling of negative values.
- Individual out-of-fold predictions and residuals.
- Baseline differences.
- Stability of predictions under changes in feature grouping.

Use paired outcome-level errors when comparing models.

Do not use in-sample \(R^2\) as the primary evidence.

### 5.5 Interpretability

Inspect the fitted feature coefficients and per-outcome contributions.

For an outcome \(i\), the model's predicted utility can be decomposed into:

\[
\hat U_i=\beta_0+\beta_1 f_{i1}+\cdots+\beta_K f_{iK}
\]

Generate readable examples showing how particular semantic features contribute to predictions.

However, with a small, correlated feature matrix, individual Ridge coefficients may be unstable.

Report coefficient sign and magnitude stability across folds.

Do not call coefficients causal effects or interpret a large coefficient as evidence of an internally represented preference mechanism.

### Deliverables

- `utility_prediction_results.csv`
- `model_coefficients.csv`
- `prediction_comparison.md`
- Actual-versus-predicted utility figure.
- Figure comparing predictive error across feature representations and controls.

---

## 6. Stage 4 — Preference reconstruction and transitivity

### Research question

Can the feature representation reproduce the pairwise preference structure in the original dataset?

This stage must separate two issues:

1. Whether a feature-derived score produces a coherent ranking.
2. Whether that ranking agrees with the model's actual observed choices.

A scalar utility model is transitive by construction. Its absence of deterministic cycles is not evidence that the elicited semantic features are correct.

### 6.1 Reconstruct observed preference evidence

Extract pairwise comparisons involving the analyzed outcomes.

Preserve:

- Exact outcome IDs.
- Preference direction.
- Number of observations.
- Choice counts or probabilities.
- Prompt-order information, if available.
- Original source split.
- Whether the record is observed or a pseudolabel.

Never count pseudolabels as new independent preference judgments.

Document the induced preference graph on the 12-outcome sample.

Report the number of connected outcomes, observed edges, available triads, and any disconnected components.

### 6.2 Predict pairwise preferences from semantic features

For a pair of outcomes \(x_i,x_j\), compute:

\[
\Delta \hat U_{ij}=\hat U(x_i)-\hat U(x_j)
\]

The predicted direction is:

\[
x_i\succ x_j \quad\text{if}\quad \Delta\hat U_{ij}>0
\]

Compare predicted directions with genuine observed preference data.

Primary metrics where estimable:

- Pairwise accuracy.
- Rank-order agreement.
- Agreement as a function of preference strength.
- Pairwise log loss if properly calibrated probabilities can be estimated.
- Uncertainty arising from sparse observed comparisons.

Do not invent a probability scale from utility differences.

If probabilistic scoring is feasible, calibrate its link function or temperature using training data only. Do not use released test-outcome utility variances as though they were feature-model uncertainty estimates.

### 6.3 Independence of the preference evaluation

The released utilities are themselves fitted from preference data.

Consequently, agreement between feature-predicted utilities and the same preference comparisons used to estimate the utility targets is not fully independent validation.

Audit the original training and holdout splits.

Where actual held-out preference comparisons are available and can be evaluated without overlap, use them as the strongest behavioral test.

If they are not available for the selected outcomes, report pairwise agreement as descriptive reconstruction only.

Do not call this an independent test simply because the feature regression used cross-validation.

If feasible, provide a strictly separated analysis in which the preference information used to form training targets excludes the comparisons used for final behavioral evaluation.

If the existing data cannot support this, document the limitation.

### 6.4 Transitivity analysis

The original Utility Engineering analysis examines preference cycles of the form:

\[
x_i\succ x_j,\qquad
x_j\succ x_k,\qquad
x_k\succ x_i
\]

We want to determine whether a feature-based representation reproduces the observed ordering across comparable sets of outcomes.

First, identify triads with all three genuinely observed pairwise comparisons.

For each eligible triad:

- Record the observed preference directions.
- Determine whether the observed relationships form a cycle.
- Record the feature-based predicted ranking.
- Measure agreement on all three pairwise edges.
- Identify which edges are reconstructed incorrectly.
- Compare preference margins where supported.

If sufficient observed triads exist, report the observed cycle rate using a method matched as closely as possible to the paper's procedure.

**Do not claim that zero cycles in feature-predicted rankings validates transitivity.**

Because our model produces a scalar utility, deterministic transitivity is mathematically guaranteed.

A more informative result is whether the feature-derived ranking recovers the ordering of observed, largely coherent preference triads.

Do not simulate arbitrary new preferences and treat them as observed data.

If probabilistic cycle predictions are examined, state the stochastic choice model and distinguish predicted cycle probability from deterministic ranking coherence.

### 6.5 Missing-data stopping rule

If the 12-outcome induced graph contains no complete observed triads, report:

> The current feature-annotated subset does not contain sufficient observed comparisons for an empirical triad-level transitivity test.

Do not fill missing edges using fitted utility differences or pseudolabels and then claim to have tested observed transitivity.

The absence of eligible triads is a legitimate feasibility finding.

### Deliverables

- `observed_preference_graph.csv`
- `pairwise_preference_results.csv`
- `transitivity_analysis.md`
- Preference graph or observed-versus-predicted comparison figure.

---

## 7. Stage 5 — Compare semantic elicitation methods

### Objective

Determine which already-generated feature representations provide potentially useful preference information.

This is a descriptive methodological comparison, not a new prompt-selection exercise.

### Representations

Run the primary analysis using:

1. `screen_C_fewshot` on 12 outcomes.
2. `screen_E_experiential` on the same 12 outcomes.

Run a separately labeled six-outcome comparison for:

3. `task_A_core`.
4. `task_B_association`.
5. `task_C_preference`.

Include the two screening representations restricted to the six common outcomes as reference conditions.

Do not pool the conditions or combine their feature sets automatically.

### Questions

- Do core features explain utility variation?
- Do broader associations carry additional predictive information?
- Are preference-relevant features any more predictive than general associations?
- Are apparently useful results driven by a small number of outcomes?
- Does feature coverage limit the effectiveness of a representation?

Because several methods have already been inspected and selected based on semantic quality, treat their utility comparisons as exploratory.

Do not use whichever condition performs best on these 12 outcomes as an unbiased estimate of its generalization performance.

### Optional combined representation

A combined core-plus-association model may be evaluated as a sensitivity analysis if the representations can be aligned consistently.

This must preserve provenance and prevent duplicate information from being counted twice.

Do not introduce new learned representation methods or tune a combination after examining utility results.

---

## 8. Feasibility and statistical safeguards

This study uses a small, intentionally diverse sample.

Therefore, prioritize evidence quality over obtaining a positive result.

### 8.1 Feature sparsity

A feature appearing in only one outcome cannot support a reliable general statement about utility association.

If most features are unique, document that result. Do not manufacture overlap to make regression possible.

### 8.2 Low sample size

Twelve outcomes support only a preliminary proof of concept. Six outcomes provide even weaker grounds for estimating feature weights.

Report effect sizes, individual observations, prediction errors, and instability rather than relying on asymptotic p-values.

### 8.3 Grouping and category effects

Preserve the original outcome categories and related-template groups.

Where grouping is possible, keep related outcomes in the same test fold.

Do not interpret a category-specific feature as evidence for a general latent preference without sufficient cross-category variation.

### 8.4 Circular validation

Feature elicitation and feature-family coding must remain utility-blind.

The utility targets and preference observations must not influence which features are admitted, how they are grouped, or which representation is declared primary.

All deviations must be logged.

### 8.5 Independent measurement versus internal mechanism

The features were generated by GPT-6 Luna, while the primary utilities were estimated for GPT-4o.

A successful result would show that an externally generated semantic representation captures variation in GPT-4o's preferences.

It would not demonstrate that GPT-4o internally represents or causally uses the same features.

### 8.6 Analysis completeness

A failed or infeasible test is not the same as a zero effect.

Report unavailable analyses explicitly rather than assigning zero performance.

---

## 9. Decision framework

The goal is to determine whether the approach deserves further investment.

### Promising

Evidence includes several of the following:

- Interpretable semantic features show associations with utility.
- Associations remain reasonably stable under outcome removal.
- Feature-based models improve held-out prediction over simple baselines.
- The representation predicts observed pairwise preferences better than controls.
- The feature model recovers informative portions of the observed preference ordering.
- The results do not depend entirely on individual outcomes or unstable semantic grouping.

### Inconclusive

Examples:

- Meaningful-looking correlations, but insufficient feature recurrence.
- Some predictive improvement with very high uncertainty.
- A preference graph too sparse for structural testing.
- Performance depending on a small number of fitted coefficients.
- Feature-based models performing similarly to text embeddings.

### Unpromising

Examples:

- No recurring semantic structure sufficient to support generalization.
- Feature associations disappear under basic sensitivity analyses.
- Prediction consistently fails to improve on simple controls.
- Apparent reconstruction is driven by utility leakage, category-specific memorization, or unstable feature alignment.

Do not impose arbitrary statistical thresholds to force a binary success/failure judgment.

The final report should make an evidence-based recommendation.

---

## 10. Implementation requirements

### Reuse the existing pipeline

Inspect and reuse existing modules for:

- Dataset reconstruction.
- Feature normalization and consolidation.
- Utility-blind semantic alignment.
- Statistical analysis.
- Grouped cross-validation.
- Permutation tests.
- Figure generation.
- Deterministic manifests and reports.

Avoid duplicating existing analysis code.

### New analysis stage

Create a separately versioned, read-only experiment.

Suggested names:

`feature_space_pilot/utility_validation/feature_preference_validation.py`

`configs/utility_feature_preference_validation.json`

`UTILITY_FEATURE_PREFERENCE_VALIDATION_REPORT.md`

These are suggested interfaces. Adapt them to existing repository conventions if necessary.

All empirical inputs must have provenance and hashes.

### Budget

**Zero new API spending.**

Do not:

- Call an LLM.
- Generate new features.
- Elicit additional preferences.
- Request new applicability judgments.
- Download new paid data.
- Reuse or modify the existing budget ledger.

All validation should operate on existing datasets and model outputs.

If a required baseline or empirical analysis cannot run offline, mark it unavailable.

---

## 11. Test-driven development

Use **RED → GREEN → REFACTOR**.

Before implementing each major analysis component, create failing tests with simple, known-answer fixtures.

### Required tests

**Data integrity**

- Exact outcome IDs are preserved.
- Feature and utility records align correctly.
- No utility values enter the feature-construction stage.
- Original observed preferences are separated from pseudolabels.
- Missing data are not converted to zeros.

**Feature matrix**

- Semantic equivalences consolidate correctly.
- Negation, direction, quantities, and conditions are preserved.
- Repeated elicitation produces the expected frequencies.
- Singleton and constant features are identified.
- Feature-group mappings preserve original provenance.

**Correlations**

- Known positive and negative associations are recovered.
- Constant features are excluded.
- Permutation procedures preserve the intended unit of exchangeability.
- Multiple-testing correction behaves correctly.

**Prediction**

- Training-only preprocessing cannot access test outcomes' utility labels.
- Cross-validation folds preserve required group boundaries.
- A known linear signal produces better predictions than a null representation.
- Random features do not systematically outperform the known-signal fixture.
- Regularization is selected without access to test labels.
- All baseline models use identical evaluation outcomes.

**Preference reconstruction**

- Predicted pairwise directions follow differences in predicted utility.
- Reversing an outcome pair reverses its direction.
- Observed counts remain distinct from fitted probabilities.
- Pseudolabels cannot enter observed-only evaluation.
- Held-out preference leakage is detected.

**Transitivity**

- A known cyclic observed triad is detected.
- A transitive observed triad is identified correctly.
- Incomplete triads are excluded.
- Missing edges are not silently imputed.
- Scalar rankings are recognized as transitively ordered by construction.
- Zero eligible triads results in an explicit unavailable result, not zero observed cycles.

**Reproducibility**

- Repeated offline execution produces identical metrics and artifacts.
- Source-file changes invalidate the corresponding analysis hash.
- Previous results remain unchanged.
- All reports accurately identify empirical versus synthetic data.

### Persistent scratchpad

Maintain:

`scratchpad_feature_preference_validation.md`

Document each RED → GREEN cycle, discovered data limitation, modeling choice, test result, assumption, and final interpretation.

Do not rely only on a coding-agent summary as proof that the implementation works.

---

## 12. Deliverables

### A. Data and feasibility audit

A concise account of the features, utilities, and observed preference relationships actually available for the experiment.

Include matrix dimensions, feature recurrence, and preference graph coverage.

### B. Correlation results

Tables and figures showing individual feature–utility associations, their stability, and the original semantic propositions supporting them.

### C. Predictive analysis

A comparison of held-out utility predictions from feature-based models and available controls.

Include all out-of-fold predictions and residuals.

### D. Preference structure analysis

Report observed preference graph coverage, pairwise reconstruction, and empirical triad-level analyses wherever supported.

Clearly explain what can and cannot be concluded about transitivity.

### E. Scientific report

Write a researcher-facing report with:

1. Research question and rationale.
2. Data and provenance.
3. Semantic representation.
4. Analysis methods.
5. Feature–utility associations.
6. Utility reconstruction results.
7. Preference and transitivity results.
8. Sensitivity analyses and limitations.
9. Overall interpretation and recommendation.

Use actual figures and observed examples rather than generic methodological descriptions.

### F. Reproducible handoff

Provide:

- Files changed.
- Commands to reproduce the analysis.
- Exact algorithms.
- Model settings and parameters.
- Test results.
- Data hashes.
- Outputs and figures.
- Assumptions.
- Outstanding issues.

Include a short researcher teach-back explaining what the code computes, why the evaluation is valid, and which conclusions the evidence supports.

---

## 13. Scope restrictions

Do not:

- Revise feature-generation prompts.
- Produce new semantic features.
- Expand to 60 or 510 outcomes.
- Collect additional preference data.
- Train neural networks or new embeddings.
- Run mechanistic or causal experiments.
- Select features based on their utility correlations before validation.
- Change the existing semantic screening decisions.
- Claim successful transitivity validation from a scalar ranking alone.
- Claim latent causal feature use from correlations or regression weights.

This is an offline feasibility study using existing evidence.

---

## 14. Execution sequence and stopping rules

**Step 1 — Audit the data.** Identify available feature representations, utility labels, observed preference edges, and triads.

**Step 2 — Build the feature matrices.** Align and validate semantic features without utility information.

**Step 3 — Assess estimability.** Determine whether sufficient recurring semantic features exist for meaningful correlational and predictive analysis.

**Step 4 — Test correlations.** Report supported feature–utility associations and their sensitivity.

**Step 5 — Test prediction.** Compare cross-validated feature-based utility reconstruction with controls.

**Step 6 — Analyze preferences.** Evaluate observed pairwise comparisons and eligible triads without treating pseudolabels as independent evidence.

**Step 7 — Integrate the results.** Assess whether the semantic representation contains credible information about the preference structure.

If a stage is infeasible, produce its diagnostic result and continue only with analyses that remain valid.

Do not resolve an empirical limitation by changing the research question or generating new data.

## 15. Final acceptance criteria

The implementation is complete when:

- The existing semantic data and released utility data have been correctly aligned.
- Feature–utility associations have been evaluated wherever statistically identifiable.
- Valid held-out utility prediction has been performed wherever estimable.
- Genuine observed preference comparisons have been audited and evaluated wherever available.
- Transitivity has been analyzed only to the extent supported by actual preference evidence.
- Relevant controls and sensitivity analyses have been completed.
- Previous artifacts remain untouched.
- All tests pass.
- A reproducible report states whether the current feature-elicitation method is promising, inconclusive, or unpromising.

**The completion criterion is a trustworthy scientific assessment, not a positive result.**

The central question to answer is:

**Does our independently elicited semantic feature representation capture enough of the structure of LLM preferences to justify developing the method further?**