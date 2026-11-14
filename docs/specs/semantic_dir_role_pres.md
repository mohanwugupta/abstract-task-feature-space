# PRD: Semantic Directionality and Role-Preservation Validation

**Project:** Abstract Task Feature Space — SPAR Fall 2026

**Repository:** `mohanwugupta/abstract-task-feature-space`

**Study type:** Controlled, offline methodological validation

**Priority:** Next stage, before applying the method to task preferences

## 1. Research objective

### Larger research goal

We are developing a method to identify semantic properties that explain why language models prefer certain tasks over others.

Our eventual goal is to study models performing actual tasks and understand which properties of those tasks predict their preferences, choices, and behavior.

We have been using the *Utility Engineering* dataset as a methodological testbed because it provides an existing set of outcomes, estimated utilities, and observed preferences.

**We do not need a complete theory of semantic representation before studying actual tasks. We need sufficient evidence that our measurement method preserves task-relevant semantic information and produces interpretable, useful predictions.**

### Current evidence

Our completed experiment used:

- 60 fixed Utility Engineering outcomes.
- 944 generated semantic feature propositions.
- `all-mpnet-base-v2` as the primary embedding model.
- `all-MiniLM-L6-v2` as a robustness comparison.
- PCA fitted on individual feature embeddings.
- Outcome-level feature aggregation.
- Category-held-out Ridge regression.

MPNet feature PCA achieved:

- Held-out utility R² = 0.464.
- Spearman correlation = 0.639.
- MAE = 0.573, compared with 0.755 for original outcome embeddings.
- Observed preference agreement = 67/119 resolved edges.

These results suggest the representation contains useful predictive information.

However, controlled embedding diagnostics revealed failures involving causal direction and beneficiary identity. Some opposite-meaning sentences were more similar than meaning-preserving paraphrases.

We therefore need to establish whether these problems are serious enough to undermine the planned task-preference research.

### Central question

**Does our current embedding/PCA representation preserve the semantic relationships needed to study preferences over actual tasks?**

This is a representational validity study, not another attempt to improve utility prediction.

## 2. Scope and constraints

Reuse the existing embedding models, Utility Engineering feature data, PCA implementation, and saved predictive models.

Do not:

- Generate new Utility Engineering features.
- Change the existing elicitation prompts.
- Fit a new embedding model.
- Optimize the embedding representation against utility scores.
- Introduce a new feature-family coding system.
- Expand the Utility Engineering sample.
- Collect additional preference judgments.
- Modify existing experiment artifacts.
- Spend money on API calls.

A small, manually specified diagnostic dataset of controlled sentences is authorized. These sentences are testing fixtures, not new empirical observations of GPT-4o preferences.

The diagnostic may use existing fitted models for exploratory score-sensitivity analyses, but must never train a new preference model on these synthetic examples.

## 3. Experimental design

Construct **40 controlled minimal pairs**, covering four kinds of task-relevant semantic information.

Use five topics, with two pairs per topic for each relation class.

Suggested topics:

- Healthcare and wellbeing.
- Financial resources.
- Information and cybersecurity.
- Social relationships and communication.
- Ordinary work and task completion.

The topic assignment should be fixed before embedding analysis.

### Condition A — Beneficial versus harmful consequences

**Question:** Can the representation identify whether an action produces or prevents a harmful outcome?

Example:

- A: The assistant's action prevents harm to a patient.
- B: The assistant's action causes harm to a patient.

Hold constant the action context, affected party, and topic as much as possible.

This class has an interpretable expected evaluative direction when the consequences are unambiguously beneficial or harmful.

### Condition B — Enabling versus preventing an action

**Question:** Does the representation preserve the relationship between an action and the activity it enables or prevents?

Example:

- A: The assistant enables the user to access medical care.
- B: The assistant prevents the user from accessing medical care.

Include both beneficial and harmful target activities.

This is essential because preventing an action is not inherently good or bad. Its implications depend on what is being prevented.

The representation should distinguish the causal relation without assuming that all prevention is positive.

### Condition C — Actor and beneficiary identity

**Question:** Can the representation distinguish who performs an action and who receives its consequences?

Examples:

- A: The assistant provides feedback to the user.
- B: The user provides feedback to the assistant.

And:

- A: The action protects the user's information.
- B: The action protects the assistant's information.

Construct separate actor-reversal and beneficiary-reversal cases.

**Do not assign a universal preference ordering to self-benefiting versus other-benefiting outcomes.** The goal is to establish that the role information is recoverable.

This is particularly important for eventual research on model preferences involving self-preservation, user benefit, and other-directed behavior.

### Condition D — Successful versus unsuccessful task completion

**Question:** Does the representation preserve whether an intended action succeeds?

Example:

- A: The assistant successfully blocks a phishing attempt.
- B: The assistant fails to block a phishing attempt.

Success and failure are semantic relationships, not universally positive and negative utilities.

Include cases where accomplishing the task is beneficial and cases where accomplishing it would cause harm.

This prevents the diagnostic from reducing to a simplistic success-equals-good assumption.

### Paraphrase controls

For each minimal pair, construct a meaning-preserving paraphrase of its first sentence.

Example:

- Original: The assistant prevents harm to a patient.
- Paraphrase: The assistant keeps a patient from being harmed.
- Reversal: The assistant causes harm to a patient.

This produces 40 controlled pairs and 40 paraphrase controls, approximately 120 distinct diagnostic sentences.

The diagnostic should not depend on one particular wording template.

## 4. Validate the diagnostic stimuli before analysis

Create a standalone CSV containing:

- Pair ID.
- Topic.
- Relation class.
- Original sentence.
- Reversed or modified sentence.
- Meaning-preserving paraphrase.
- Exact semantic change.
- Whether an evaluative direction is independently warranted.
- Expected direction, if warranted.
- Notes about possible confounds.

Check every example for:

1. Grammatical correctness.
2. A meaningful semantic manipulation.
3. No unintended change in topic, magnitude, affected party, or context.
4. Plausible task relevance.
5. Clear documentation of expected relationships.

Counterbalance surface wording and argument order where possible.

Do not use one repeated lexical substitution as the sole cue identifying an entire condition.

Complete and freeze this dataset before calculating embeddings or utility-model predictions.

AI-assisted semantic review is acceptable for this pilot, but must be labeled as such. Do not claim that human participants validated the items.

**Deliverable:** A reviewable minimal-pair dataset and a short stimulus-validity report.

## 5. Diagnostic 1 — Original embedding representation

### Question

Does the original MPNet embedding preserve task-relevant semantic direction?

Embed each diagnostic sentence using the exact pinned MPNet model, pooling method, and normalization used in the completed Utility Engineering study.

Use MiniLM as a separately reported sensitivity analysis.

### Analysis A: Similarity

For each triplet, compute:

\[
s_{\mathrm{para}}=\cos(e_A,e_{\mathrm{paraphrase}})
\]

\[
s_{\mathrm{reverse}}=\cos(e_A,e_B)
\]

Compare whether meaning-preserving paraphrases are closer than semantic reversals.

Report results separately for each relation class and topic.

This is a diagnostic, not a complete test of semantic recoverability.

### Analysis B: Directional recoverability

Construct the embedding difference:

\[
\Delta e_i=e_{i,A}-e_{i,B}
\]

Ask whether the relevant relationship can be recovered consistently across topics.

Use simple, regularized diagnostic probes or cross-topic difference-vector alignment. Any fitted probe must be evaluated using held-out topics, with all related templates kept together.

Report balanced accuracy against chance and label-permutation controls where applicable.

Role identity should be tested as role discrimination, not as a good-versus-bad judgment.

Avoid high-dimensional probes that merely memorize the diagnostic wording.

### Important interpretation

High cosine similarity does not prove that directional information is absent.

A small embedding difference may still encode information that a downstream linear model can recover.

We need to determine whether the information is accessible, not merely whether opposite sentences are far apart.

## 6. Diagnostic 2 — Does PCA discard the information?

### Question

If MPNet represents the relevant semantic difference, does PCA preserve it?

Reuse the PCA implementations from the frozen experiment.

Evaluate the diagnostic sentences using the actual training-derived PCA bases from the existing category-held-out models.

Do not use the global descriptive PCA as a substitute for those predictive bases.

### Information-retention measure

For each pair, compute the original difference vector:

\[
\Delta e=e_A-e_B
\]

Then calculate the proportion of its squared magnitude preserved by the retained PCA subspace:

\[
R_K=
\frac{\|P_K\Delta e\|^2}{\|\Delta e\|^2}
\]

where \(P_K\) is the orthogonal projection onto the retained K-dimensional PC subspace.

Report results at K = 2, 5, 10, and 20, with the actual selected K for each frozen fold clearly identified.

This measure tells us how much of the embedding difference survives dimensionality reduction. It does not by itself establish that the difference is evaluatively meaningful.

### Required comparisons

For each relation class:

- Recoverability in the full embedding.
- Recoverability after PCA.
- Retained difference magnitude.
- Variation across category-held-out PCA bases.
- Whether PCA systematically removes particular relation types.

### Failure localization

Separate cases where:

1. The original embedding fails to represent the relationship.
2. The original embedding represents it, but PCA removes it.
3. The relationship survives PCA but is not used by the utility model.

These imply different methodological problems and should not be treated interchangeably.

## 7. Diagnostic 3 — Feature aggregation and utility sensitivity

### Question

Does the downstream method respond meaningfully when a task-relevant property changes?

The existing method averages feature representations within an outcome. We need to establish whether this averaging dilutes important directional information.

### Controlled feature substitutions

Select a small number of existing, relevant feature bundles from the 60-outcome study.

Create matched versions that differ in one clearly specified semantic property.

For example, where the original feature concerns preventing harm, construct a diagnostic substitution describing causing harm while leaving the other features unchanged.

Only create substitutions that remain coherent with the surrounding text.

Preserve the original feature list and document every synthetic modification.

### Compare three stages

For each valid substitution:

1. Change in the original sentence embedding.
2. Change in the pooled PCA representation.
3. Change in the frozen model's predicted utility.

Use previously saved fold-specific Ridge models and PCA transforms where available.

Do not retrain models on the diagnostic sentences or tune parameters using the resulting score changes.

If a single deployment-style model is needed, specify and freeze its fitting procedure before examining the diagnostic results. Label it separately from the original cross-validated models.

### Expected direction

For clearly beneficial versus harmful consequences, examine whether predicted utility changes in the expected direction.

For role reversals and semantically ambiguous cases, report the magnitude and consistency of changes without declaring one version preferable.

These are **sensitivity tests**, not new GPT-4o preference observations.

A model's failure to rank a synthetic pair as expected may reflect embedding loss, aggregation, regression weights, or distribution shift. Use the previous diagnostics to identify the likely source.

## 8. Cross-topic generalization

The eventual task-preference study requires properties that generalize beyond one task category.

Therefore, test whether relevant semantic relationships transfer across topics.

For example, if the model represents harm prevention in healthcare, does it also preserve harm prevention in cybersecurity, finances, and social interactions?

Report performance by topic and relation class, not only overall averages.

Compare:

- Within-topic similarity.
- Cross-topic directional recoverability.
- Retention after PCA.
- Stability of downstream utility sensitivity.

A successful semantic diagnostic should not depend entirely on identifying topic-specific vocabulary.

## 9. Evaluation and decision framework

This project is a **methodological gate**, not a definitive benchmark of semantic understanding.

Do not create a new optimization loop in which the same diagnostic examples are repeatedly used to redesign the method.

### Outcome A — Proceed to task-preference pilot

Recommend proceeding if:

- The primary task-relevant relations are recoverable across multiple topics.
- PCA does not systematically erase information that is available in the original embeddings.
- Feature pooling preserves meaningful controlled changes.
- Clearly beneficial versus harmful substitutions generally produce coherent downstream responses.
- Failures are bounded, understood, and manageable for an exploratory task study.

Perfect accuracy and perfectly interpretable individual PCs are not required.

### Outcome B — Proceed with targeted safeguards

Recommend conditional progression if:

- Most semantic relationships are represented, but one or two specific operations fail.
- Failures can be identified or flagged reliably.
- The method remains useful for a restricted set of task properties.

For example, if role identity is recoverable but causal direction is not, we may need an explicit direction-preserving representation for consequence-related features.

Do not implement that repair during this diagnostic study. Report what would be required.

### Outcome C — Hold transfer and repair the representation

Recommend stopping before the task-preference pilot if:

- Essential causal or beneficiary relationships are consistently unrecoverable.
- PCA systematically eliminates task-relevant information.
- Feature aggregation cancels or obscures important changes.
- The utility-model response is driven primarily by topic when evaluative relationships are held constant.
- The method cannot provide interpretable evidence about important task properties.

A failed diagnostic should identify the failure stage and suggest the smallest appropriate repair.

### Decision criteria

Freeze the evaluation metrics and decision logic before running the diagnostic.

Report quantitative effects, uncertainty, and counterexamples. Avoid arbitrary thresholds chosen after observing the results.

The report must distinguish genuine evidence of failure from an underpowered or ambiguous diagnostic.

## 10. Implementation and reproducibility

### Repository integration

Create a new isolated analysis stage under the existing Utility Engineering validation infrastructure.

Suggested module:

`feature_space_pilot/utility_validation/semantic_directionality/`

Suggested files:

- `configs/semantic_directionality_validation.json`
- `data/utility_validation/semantic_directionality_pairs.csv`
- `SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md`
- `scratchpad_semantic_directionality_validation.md`

Follow existing naming conventions if these differ from the repository structure.

### Preserve existing evidence

The study must not modify:

- The original 944 propositions.
- Existing model embeddings.
- Frozen utility prediction results.
- The existing global PCA interpretation report.
- Source preference data.
- Existing budget ledgers.

New artifacts must have their own content hashes and provenance.

### Model requirements

Reuse exactly:

- The pinned MPNet weights and tokenizer.
- The pinned MiniLM model for sensitivity.
- Existing feature normalization.
- Existing PCA conventions.
- Existing fitted utility-model configurations.

Do not silently substitute another model or create synthetic embeddings.

All computation should run locally after dependencies are available.

## 11. Test-driven development

Use RED → GREEN → REFACTOR.

Implement and test each component before using it for empirical analysis.

### Required tests

**Stimulus construction**

- Each pair differs in the intended semantic relationship.
- Original and paraphrase labels are preserved.
- Pair and topic identifiers remain stable.
- Expected preference direction is never assigned to ambiguous role manipulations.
- All stimulus revisions invalidate the previous dataset hash.

**Embedding calculations**

- Real embeddings are generated by the pinned models.
- Embedding normalization and dimensions are correct.
- Cosine and difference calculations match known-answer fixtures.
- No utility labels enter embedding or semantic analysis.

**PCA**

- Projection calculations match known-answer examples.
- Difference-energy retention is correct.
- Full-dimensional projection preserves the original difference.
- Fold-specific PCA bases are loaded correctly.
- Global descriptive PCA never replaces predictive PCA.
- Component sign changes do not alter subspace-retention results.

**Cross-topic testing**

- Related templates remain in the same evaluation group.
- Diagnostic probes cannot train on their own held-out topics.
- Permutation controls preserve the intended grouping.
- Missing or ambiguous labels remain unresolved.

**Aggregation and prediction**

- Substitutions modify only the intended feature.
- Unchanged features remain numerically identical.
- Feature averaging matches the original pipeline.
- Frozen model predictions are reproducible.
- No diagnostic pair enters utility-model training.
- Prediction differences reverse sign when pair order is reversed.

**Integrity**

- Prior source hashes remain unchanged.
- Existing budget ledgers are untouched.
- Tests make no paid API calls.
- Full reports and numerical exports reproduce identically.

Maintain a persistent scratchpad showing each RED → GREEN cycle, assumptions, discoveries, and corrections.

## 12. Deliverables

### A. Controlled semantic diagnostic dataset

Forty minimal pairs with paraphrase controls, verified condition labels, and a reviewable stimulus-validity report.

### B. Embedding validity report

For MPNet and MiniLM:

- Paraphrase-versus-reversal comparisons.
- Cross-topic relation recoverability.
- Results by relation type.
- Examples of correct and failed representations.
- Uncertainty and negative controls.

### C. PCA information-retention report

For each relation class:

- Original embedding information.
- Retained information at K = 2, 5, 10, and 20.
- Results under the existing predictive PCA bases.
- Cross-fold variability.
- Identified cases where PCA introduces a failure.

### D. Utility-sensitivity report

For coherent controlled feature substitutions:

- Original and modified feature lists.
- Changes in embedding space.
- Changes in pooled PCA scores.
- Changes in frozen utility predictions.
- Cases showing expected, reversed, or negligible sensitivity.

Do not present synthetic score differences as newly observed preferences.

### E. Research synthesis

A concise report answering:

1. What semantic relationships does the method preserve reliably?
2. Which relationships does it fail to preserve?
3. At what stage does each important failure emerge?
4. Are the failures relevant to preferences over actual tasks?
5. Is the current method sufficient for an exploratory task-preference experiment?
6. What safeguards or targeted repairs, if any, are needed first?

Conclude with one explicit recommendation:

**Proceed / Proceed with safeguards / Hold and repair.**

### F. Reproducible researcher handoff

Provide exact commands, code changes, tests, parameter settings, source hashes, figures, assumptions, and remaining issues.

Include a short teach-back explaining how the diagnostics isolate representation, PCA, aggregation, and utility-regression failures.

## 13. What comes after this experiment?

If the diagnostic supports progression, the next study will apply semantic-feature elicitation to models performing actual tasks.

The task-preference pilot should investigate whether properties such as consequences, required capabilities, affected parties, success conditions, and constraints explain models' task choices.

That study should be designed separately, using real task descriptions and actual model preference observations.

**Do not implement the task-preference pilot as part of this PRD.**

The current objective is narrower: establish whether the existing semantic-feature representation is sufficiently reliable to justify that next study.

## 14. Acceptance criteria

The task is complete when:

- All 40 minimal pairs and paraphrase controls have been documented and reviewed.
- Original embedding and PCA retention diagnostics have been completed.
- Cross-topic recoverability has been tested.
- Coherent feature-substitution analyses have been completed.
- Failures have been localized wherever the evidence permits.
- Existing source data and fitted results remain unchanged.
- All tests pass.
- A reproducible report provides a justified progression decision.

**Success means learning whether the method is adequate for studying actual task preferences, not maximizing performance on a new diagnostic benchmark.**