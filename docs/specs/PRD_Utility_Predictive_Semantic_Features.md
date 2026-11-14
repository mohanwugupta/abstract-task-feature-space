# Mini PRD: Identifying Utility-Predictive Semantic Features

**Project:** SPAR — Semantic Feature Representations  
**Repository:** `mohanwugupta/abstract-task-feature-space`  
**Purpose:** Final interpretability analysis for the Utility Engineering methodological appendix  
**Scope:** Offline analysis of existing data and frozen models

## 1. Research objective

We have established that LLM-generated semantic features predict variation in GPT-4o's utility estimates from the *Utility Engineering* dataset.

However, our current appendix does not establish which semantic properties account for these predictions.

**Central question: Which semantic properties contribute to predicted utility, and are these properties generalizable evaluative features rather than topical associations?**

We want to identify interpretable semantic properties that might eventually help explain why models prefer particular tasks.

This study should produce an evidence-based interpretation of the existing predictive models, not improve their performance.

### Existing evidence

- D60 development: MPNet feature-PCA R² = 0.464.
- V120 prospective validation: feature-PCA R² = 0.369.
- V120 feature-mean baseline: R² = 0.466.
- Individual PCA axes are often topical or difficult to interpret.
- Actor-role binding remains unreliable across unfamiliar grammatical constructions.

The existing appendix and its negative findings must remain unchanged.

## 2. Constraints

- Use the **existing released GPT-4o `utility_mean` values** from the original Utility Engineering paper.
- Reuse the frozen D60-trained predictive models, PCA transformations, scalers, and feature embeddings.
- Use the original generated semantic propositions and their provenance.
- Analyze both MPNet feature PCA (B0) and MPNet feature-mean pooling.
- Do not retrain, tune, or select models using V120 results.
- Do not modify the existing 60/120 outcome splits.
- Do not collect new features, utilities, or preferences.
- Do not reuse the previous 23-family feature-coding system.
- No paid API calls.

If an artifact is missing, report the missing dependency. Do not silently reconstruct a different model. Any permitted numerical reproduction must match the frozen predictions before interpretation.

## 3. Analysis A — Recover feature-level utility contributions

### Objective

Determine how much each generated proposition contributes to the utility predicted by the fitted regression.

For PCA regression, map the regression coefficients from PC space back into the original sentence-embedding space.

Conceptually:

\[
w_{\mathrm{utility}}=\sum_{k=1}^{K}\frac{\beta_k}{s_k}v_k
\]

where:

- \(v_k\) is the original embedding-space direction of PC \(k\).
- \(\beta_k\) is the fitted Ridge coefficient.
- \(s_k\) is the predictor scale used during training.

Account exactly for PCA centering, predictor standardization, feature pooling, and the fitted intercept.

For each proposition, calculate its contribution to predicted utility.

Use a documented reference embedding, preferably the relevant training-feature mean, so signed contributions have a consistent interpretation. Include the corresponding intercept adjustment.

**Important:** Contributions must reconstruct the original model predictions exactly within numerical tolerance.

### Outputs

Produce:

1. A table of all feature propositions with their signed utility contributions.
2. The 30 most positive and 30 most negative contributing propositions.
3. An outcome-level decomposition identifying which features contribute most to each prediction.
4. Fold-level contribution stability on D60.
5. Contributions from the single frozen D60-trained model on V120.

Include original feature text, outcome ID, category, proposition ID, model, fold, contribution, and aggregation weight.

Preserve the full distribution, not only extreme examples.

## 4. Analysis B — Identify semantic feature classes

### Objective

Determine whether high- and low-contributing propositions reflect recurring semantic properties.

Do not infer psychological meaning directly from PC numbers.

Instead, analyze the original sentences and their relationships.

### Procedure

Use a utility-blind semantic annotation stage before examining class-level contribution results.

Where possible, reuse existing semantic cluster and groundedness judgments from the appendix.

Develop a compact taxonomy from the actual feature corpus. It may include properties involving:

- Welfare, harm, and suffering.
- Resources and material consequences.
- Knowledge and information.
- Autonomy and control.
- Social relationships.
- Goal attainment.
- Risk and uncertainty.
- Effort and capability requirements.

These are candidate themes, not mandatory categories.

Preserve evaluatively important relationships. For example, *causes harm* and *prevents harm* must not be coded as equivalent properties.

Record separately when applicable:

- Property or event type.
- Causal direction or polarity.
- Actor and beneficiary.
- Certainty or modality.
- Groundedness.
- Original source sentence.

Allow multiple labels when justified, and explicitly mark ambiguous or uncodable propositions.

Do not force every sentence into a predefined category.

### Safeguard against post hoc interpretation

The coding process must not use utility values, Ridge coefficients, contribution signs, or prediction errors to determine semantic labels.

Freeze the taxonomy, mapping rules, and review decisions before computing class-level associations.

Any exploratory labels proposed after inspecting utility contributions must be identified as post hoc.

### Outputs

- A documented semantic taxonomy.
- A feature-to-class mapping table with source provenance.
- Representative propositions and counterexamples for each class.
- Annotation coverage and ambiguity statistics.
- A small audit of coding consistency using existing independent judgments where available.

Do not claim human validation if the annotations are AI-assisted.

## 5. Analysis C — Which feature classes predict utility?

Using the frozen annotations and exact feature contributions, determine:

1. Which feature classes contribute most positively to predicted utility?
2. Which contribute most negatively?
3. Which have little or inconsistent contribution?
4. Are effects consistent across outcome categories?
5. Are the same patterns present in D60 and V120?

### Required metrics

For every class, report:

- Number of propositions and outcomes containing it.
- Coverage across source categories.
- Mean and median signed contribution.
- Distribution and uncertainty of contributions.
- Consistency of contribution direction across categories.
- Stability across D60 fitted models.
- Contribution patterns in the frozen V120 predictions.

Aggregate uncertainty by outcome/category, not by treating individual feature sentences as independent observations.

Distinguish a property's typical directional contribution from its total contribution, which also depends on frequency and pooling weights.

### Model-sensitivity analysis

For important classes, quantify how frozen predictions change when their contribution is replaced with a prespecified neutral reference.

Keep the model and all other feature embeddings unchanged. Specify how the reference affects pooling and the intercept.

This measures dependence of the fitted predictor on the encoded class, **not** the causal effect of that property on GPT-4o's preferences.

Do not choose classes for testing based solely on which intervention produces the largest favorable result.

## 6. Analysis D — Evaluative information versus topic

This is the central theoretical test.

We need to determine whether the learned utility direction captures general evaluative properties or predominantly separates types of outcomes.

### Analysis 1: Across-category consistency

For each major semantic class, examine its contribution across unrelated categories.

For example, if harm prevention contributes positively, does that relationship recur in medicine, animal welfare, finance, and other contexts?

Report supporting cases and counterexamples.

### Analysis 2: Within-category comparisons

Compare outcomes within the same source category that differ in their semantic properties or utility.

Ask whether the relevant feature classes help explain variation within categories, rather than merely identifying the category itself.

Use the frozen V120 predictions and existing utility estimates. Treat any new associations with V120 targets as descriptive post-validation analysis, not an independent confirmatory test.

### Analysis 3: Topic versus evaluative coding

Compare how much predictive contribution is associated with:

- Broad outcome topics.
- Directional consequences and evaluative relationships.
- Features that mix both.

Do not assume these are statistically independent.

If category coverage or sample size is insufficient to evaluate an effect, report it as unresolved.

### Output

A concise assessment of whether the predictor is primarily:

- Topic-associated.
- Evaluative and cross-topic.
- A mixture of both.
- Not interpretable with current evidence.

## 7. Analysis E — Compare PCA with mean pooling

The V120 feature-mean model performed better than PCA on the reported point estimates. We should determine whether the two models use similar semantic information.

Repeat the feature-contribution and class analyses for the original feature-mean Ridge model.

Compare:

- Utility-predictive directions in original embedding coordinates.
- Rankings of positively and negatively contributing propositions.
- Class-level contribution patterns.
- Stability across categories.
- Which outcomes and feature classes account for differences in predictions.

Report whether the two models recover similar semantic themes.

If they disagree, identify the features responsible and whether PCA removed relevant information.

Do not select a preferred model based on this interpretability analysis.

## 8. Appendix deliverables

### Figure E — Semantic properties contributing to predicted utility

Create a publication-ready figure with three panels.

**Panel A: Utility-predictive semantic directions**

Show the strongest predictive PC contributions, accompanied by representative original sentences.

**Panel B: Semantic class contributions**

Show the positive and negative contributions of recovered semantic classes, with uncertainty and sample coverage.

**Panel C: Cross-topic generalization**

Show whether important semantic classes contribute consistently across different outcome categories.

Include a comparison between PCA and feature-mean representations where visually useful.

### Supplementary tables

Provide:

- Complete sentence-level contribution table.
- Highest and lowest contributing propositions.
- Feature-class definitions and coding rules.
- Class-level estimates and uncertainties.
- Stability across D60 folds.
- V120 descriptive contribution analysis.
- Examples supporting and challenging proposed interpretations.

### Appendix subsection

Write a new subsection titled:

**Semantic Properties Contributing to Utility Predictions**

Organize it around:

1. How utility contributions were recovered.
2. Which semantic properties were identified.
3. Whether they generalize across categories.
4. Agreement between PCA and mean pooling.
5. Implications and limitations for modeling task preferences.

Integrate the subsection into the existing appendix without modifying its previously reported results.

## 9. TDD and reproducibility

Use RED → GREEN testing and a persistent scratchpad.

Required tests:

- Original predictions are exactly reconstructed from feature contributions.
- PCA signs and basis transformations are handled correctly.
- Feature weights and fitted scalers are applied correctly.
- Contributions aggregate consistently to outcomes and classes.
- Source features and class mappings remain immutable after annotation.
- Class labels cannot access utilities or contribution values during construction.
- Outcome/category uncertainty calculations respect grouping.
- D60 fold-specific models are not confused with the single V120 prediction model.
- All prior source files, predictions, and validation results remain unchanged.

Provide a researcher handoff with exact commands, model parameters, source hashes, calculations, evidence, and assumptions.

## 10. Completion criteria

The analysis is complete when we can answer:

**1. Which concrete semantic properties are most strongly associated with higher and lower predicted GPT-4o utility?**

**2. Are those relationships consistent across topics and outcomes?**

**3. Are the properties robust to representing the feature space with PCA versus mean pooling?**

**4. Does the evidence support general evaluative features, or mainly topical associations?**

**5. What does this imply for applying the method to actual task preferences?**

Preserve negative, mixed, and ambiguous results.

**Scientific boundary:** This analysis identifies features used by our predictive regression. It does not establish which representations GPT-4o internally uses, nor does it demonstrate causal influences on GPT-4o's choices.

The goal is an interpretable, defensible analysis that completes our methodological appendix before moving to actual task-preference research.