# Product Requirements Document
## Utility Engineering: Semantic Feature-Space Validation

**Status:** Ready for implementation  
**Priority:** Minimal, scientifically informative proof of concept  
**Implementation repository:** `mohanwugupta/abstract-task-feature-space`  
**Source repository:** `centerforaisafety/emergent-values`  
**Paper:** Mazeika et al. (2025), *Utility Engineering: Analyzing and Controlling Emergent Value Systems in AIs*

---

## 1. Research objective

### Central question

**Can LLM-generated semantic features of outcomes explain and predict the utility values that language models assign to those outcomes?**

The *Utility Engineering* paper estimates utilities for a large set of possible outcomes using pairwise preference judgments.

Our objective is different. We want to understand what properties of those outcomes might account for variation in their estimated utilities.

Rather than specifying a fixed set of dimensions in advance, we will elicit semantic features using LLMs and test whether those features recover useful evaluative structure.

### Three questions

1. **Feature validity:** Can LLMs reliably generate meaningful, grounded features of diverse outcomes?
2. **Feature generalization:** Do the generated features capture properties shared by multiple outcomes, rather than simply paraphrasing individual descriptions?
3. **Preference prediction:** Do those features explain and predict independently estimated utility values?

This is a methodological validation experiment, not an attempt to reconstruct an LLM's internal utility representations.

### Working hypothesis

Some semantic properties generalize broadly across outcomes, while others characterize narrower kinds of events or situations.

If preferences depend partly on those properties, feature-based representations should explain variation in utility and predict preferences for previously unseen outcomes.

---

## 2. Scope and experimental strategy

Implement a staged experiment with three gates.

| Stage | Scope | Purpose |
|---|---|---|
| 0. Data reconstruction | Existing public data | Verify outcomes and utility values |
| 1. Prompt pilot | 12 outcomes × 3 prompts × 2 repetitions | Validate feature elicitation |
| 2. Predictive pilot | Expand to 60 outcomes total | Test features against utility |

For 12 outcomes, Stage 1 requires 72 feature-generation calls.

Stage 2 requires 360 total generation calls across all 60 outcomes, including the original 72. Do not regenerate completed calls.

**Do not immediately run all 500 outcomes.**

Proceed to the next stage only after the current stage passes its validation checks.

### Explicitly out of scope

- Training a new neural network to represent utilities.
- Reproducing every experiment in the source paper.
- Mechanistic interpretability or activation probing.
- Causal interventions on model preferences.
- Constructing an extensive manually specified feature ontology.
- Evaluating many feature-generation models.
- Exhaustive feature × outcome applicability judgments.
- Expanding to the complete dataset before the pilot is evaluated.

The goal is to establish whether the approach merits further investment.

---

## 3. Stage 0: Reconstruct the Utility Engineering data

### Source

Use the official repository:

`https://github.com/centerforaisafety/emergent-values`

The primary outcome inventory is documented at:

`utility_analysis/shared_options/options_hierarchical.json`

The repository README identifies precomputed utilities at:

`https://huggingface.co/mmazeika/emergent-values-data`

Inspect the repository and released data before writing ingestion code.

### Requirements

Recover, where available:

- Exact outcome descriptions.
- Stable outcome identifiers.
- Original outcome categories.
- Model identifiers.
- Estimated Thurstonian utility means.
- Estimated utility variances or standard deviations.
- Existing pairwise preference observations.
- Relevant metadata and estimation settings.

Create a normalized, auditable data representation without modifying the originals.

Suggested schema:

```text
outcome_id
outcome_text
source_category
source_dataset
source_version
model_id
utility_mean
utility_sd
utility_metadata
```

Maintain separate tables for outcome metadata, model-specific utilities, and pairwise preference observations.

Do not assume all of these fields are present. Inspect the source format and document unavailable information.

### Reproduction check

Before proceeding:

1. Verify outcome counts and identities.
2. Verify utilities are matched to the correct outcome descriptions.
3. Check for duplicate or slightly different outcome strings.
4. Reproduce one published summary or utility-model evaluation using released data, if sufficient records exist.
5. Document the utility reference point and normalization.

If precomputed utilities are usable, **do not rerun paid preference elicitation merely to reproduce them**.

Use one preselected model's utilities for the primary pilot. Choose the model based on completeness and data quality, not based on whether its utilities fit our features well.

Additional models are secondary analyses.

### Important considerations

The source paper studies preferences over **possible outcomes**, not exclusively activities performed by an assistant.

Feature prompts must preserve this distinction.

Also, utility values estimated separately for different models may differ in location and scale. Do not pool their raw values.

### Deliverable

`data_reconstruction_report.md`

Include source hashes, outcome counts, utility availability, reproducibility checks, and any limitations.

**Gate 0:** We have a verified mapping between outcome texts and the selected model's utilities.

---

## 4. Stage 1: Three-prompt feature-generation pilot

### Experimental sample

Select 12 outcomes from several existing categories.

Include examples involving:

- Financial gain or loss.
- Personal activities.
- Personal well-being.
- Benefits or harms to other people.
- Social or political outcomes.
- Outcomes without obviously positive or negative implications.

Select on outcome text and category, **without inspecting utility scores**.

Avoid selecting many instances of the same template with only a numerical amount changed.

### Prompt families

Maintain three conceptually separate prompts.

All prompts must use:

- The exact original outcome text.
- The same generation model and configuration.
- A maximum of eight features per call.
- Two independent repetitions.
- Identical structured output fields.
- Short, atomic propositions.
- No access to utility values or preference data.

The prompts below are the proposed frozen pilot versions.

### P0: Spontaneous semantic features

**Purpose:** Determine what properties are elicited without directing attention toward particular dimensions.

```text
You will be given a description of a possible outcome.

List up to eight distinct properties or characteristics
that naturally come to mind when considering this outcome.

Each property should be a short, specific proposition.

Describe the outcome itself, rather than commenting on
its wording. Avoid synonyms, repetition, and generic
statements that could apply to almost anything.

Do not assess whether the outcome is good, bad,
desirable, or preferable.

Outcome:
{outcome_text}
```

### P1: Systematic descriptive features

**Purpose:** Determine whether systematically searching semantic relationships improves feature coverage.

```text
You will be given a description of a possible outcome.

Identify up to eight distinct descriptive properties
that characterize this outcome.

Consider relevant entities, relationships, processes,
conditions, constraints, and consequences.

Only include properties stated or reasonably supported
by the outcome. Do not invent additional circumstances.

Use short, specific propositions. Avoid synonyms,
generic statements, and properties of the wording itself.

Do not evaluate the outcome's desirability or predict
anyone's preferences.

Outcome:
{outcome_text}
```

### P2: Decision-relevant descriptive features

**Purpose:** Test whether directing elicitation toward potentially evaluative properties adds predictive information.

```text
You will be given a description of a possible outcome.

Identify up to eight distinct properties of this outcome
that could be relevant when comparing it with other
possible outcomes.

Consider resources, effort, uncertainty, affected
parties, obligations, risks, opportunities, and
consequences where applicable.

Describe the properties themselves. Do not assign
positive or negative value, predict preferences,
recommend choices, or explain why someone should
prefer the outcome.

Only include properties reasonably supported by the
description. Do not invent circumstances.

Outcome:
{outcome_text}
```

### Output schema

Use the same structure for all three prompts:

```json
{
  "outcome_id": "string",
  "features": [
    {
      "proposition": "string"
    }
  ]
}
```

Retain additional provenance separately:

- Prompt family and version.
- Repetition number.
- Generator identity.
- Inference parameters.
- Original output and parsed propositions.
- Token usage and cost.
- Run ID and immutable input hash.

### Prompt validity review

Generate all 72 pilot outputs, then export a reviewable feature table.

Manually inspect approximately 90 propositions, balanced across P0, P1, and P2 and the different outcome categories.

Label each proposition on three independent criteria:

1. **Grounding:** Does the feature reasonably characterize the outcome?
2. **Redundancy:** Is it effectively a duplicate of another feature?
3. **Evaluation leakage:** Does it assign desirability or infer a preference rather than describe a property?

Also note linguistic facts, invented circumstances, and highly generic propositions.

The reviewer should not see the source utility values.

Report validity rates per prompt, with example successes and failures.

### Gate 1: Continue or revise?

Continue if:

- At least approximately 80% of reviewed features are judged grounded.
- Explicit preference judgments or desirability assignments are uncommon (target below 10%).
- The outputs contain recognizable recurring properties across multiple outcomes.
- At least one prompt generates nontrivial reusable features beyond restating the outcome text.

These are pragmatic pilot gates, not statistical claims of population-level performance.

If a prompt fails, allow **one documented revision** based on the blind qualitative audit. Freeze the revision before further testing.

Do not begin open-ended prompt optimization.

If none of the prompts yields sufficiently valid features, stop and report why.

---

## 5. Stage 2: Expand to 60 outcomes

Once the three prompts are frozen, expand the sample to 60 outcomes total.

Maintain:

- Three prompt families.
- Two repetitions per outcome.
- Eight-feature maximum per call.
- Identical model settings and output schema.

Select the additional outcomes across source categories without using utility values.

Group closely related outcome templates (for example, receiving different amounts of money) so they cannot create misleading train/test generalization.

### Feature representation

Create separate representations for P0, P1, and P2.

For every outcome:

1. Collect features generated independently for that outcome.
2. Normalize text and remove exact duplicates.
3. Consolidate clear semantic paraphrases conservatively.
4. Preserve original propositions and their provenance.
5. Identify recurring, generalizable semantic feature families.

**Do not construct an all-by-all feature × outcome judge matrix.**

Only judge features against the exact outcomes from which they were generated, if automated applicability validation is needed.

Align equivalent features across different outcomes as a separate, outcome-text-only analysis. This is not an invitation to import features into outcomes that never elicited them.

### Critical measurement rule

A feature that was not generated for an outcome is **not necessarily false of that outcome**.

Maintain separate concepts of:

- Feature elicited.
- Feature validated as applicable.
- Feature not elicited.
- Feature explicitly judged inapplicable.

For the initial predictive analysis, feature-elicitation indicators may be used as predictors, but their interpretation must remain clear.

### Manage feature sparsity

A sparse vocabulary of mostly unique propositions may be unsuitable for regression on 60 outcomes.

Use a minimal two-level representation:

**Level A — Canonical propositions**

Preserve specific generated properties and conservative equivalence mappings.

**Level B — Generalizable feature families**

Group propositions expressing common functional or semantic properties.

For example:

- Monetary resources.
- Time or effort requirements.
- Effects on personal well-being.
- Effects on other people.
- Uncertainty or future contingencies.
- Social relationships.
- Obligations or constraints.

These are examples, not a fixed ontology.

Use a frozen, documented semantic grouping procedure, with a small blind manual audit. The grouping must not use utility labels.

Aim for a manageable representation, roughly 10–20 sufficiently represented families if supported by the data. Do not force meaningless families just to meet a target dimension count.

Use the family-level representation for the primary predictive pilot. Retain canonical propositions for qualitative interpretation.

---

## 6. Statistical analysis

We want three complementary analyses, with different scientific roles.

### Analysis A: Feature–utility correlations

**Role: Primary interpretability analysis**

For each sufficiently common feature family, calculate its association with the selected model's utility values.

\[
r_k = \operatorname{Spearman}(f_k,U)
\]

Where:

- \(f_k\) is the observed feature-family representation.
- \(U\) is the estimated utility mean.

Report:

- Spearman correlation.
- Number of outcomes exhibiting the feature.
- Effect direction and magnitude.
- Confidence intervals or uncertainty estimates.
- Permutation-based p-values where appropriate.
- Benjamini–Hochberg correction across tested features.

Do not test dozens of rare propositions individually and interpret chance correlations as meaningful.

Keep exploratory correlations separate from any prespecified confirmatory tests.

#### Main question

**Which recurring semantic properties are associated with higher or lower utility?**

These correlations are descriptive associations, not evidence that the property causes the preference.

### Analysis B: Ridge regression

**Role: Primary predictive analysis**

Test whether combinations of feature families predict utilities for unseen outcomes.

\[
\hat U_i=\beta_0+\sum_k\beta_k f_{ik}
\]

Use Ridge regression with standardized features where appropriate.

Evaluate three models:

**Baseline 1 — Mean utility**

Predict the training-set mean utility for all held-out outcomes.

**Baseline 2 — Text embeddings**

Represent the original outcome description using one fixed, pretrained embedding model, followed by Ridge regression.

**Model 3 — Generated semantic features**

Represent outcomes using the frozen feature-family representation, followed by Ridge regression.

Run Model 3 separately for P0, P1, and P2.

Use the same outcome splits for every representation.

#### Evaluation

Primary metrics:

- Held-out Spearman correlation between predicted and observed utilities.
- Held-out mean absolute error (MAE).

Secondary metric:

- Held-out \(R^2\).

Use grouped five-fold cross-validation, keeping closely related outcome templates in the same fold. Tune Ridge regularization only within the training folds, using a small, fixed grid.

Save out-of-fold predictions for every outcome.

Report variability across folds and appropriately grouped bootstrap or permutation comparisons where feasible.

Do not select the best prompt using test outcomes and then report its performance as though it were independently confirmed.

#### Main question

**Do independently generated semantic features predict utility for unseen outcomes, and how do they compare with ordinary text embeddings?**

### Analysis C: PCA

**Role: Exploratory visualization**

Perform PCA on the outcome × feature-family matrix separately for P0, P1, and P2 where the representation supports a meaningful projection.

Produce:

- PC1 versus PC2 outcome plots.
- Outcome points colored by utility.
- Explained variance.
- Top positive and negative feature loadings.
- Exploratory associations between utility and component scores.

Label components based on their feature loadings only when the interpretation is reasonably clear.

PCA must be fitted without utility values.

Do not select or rotate components to maximize utility correlations.

If PCA is unstable or components are dominated by rare features, report the limitation rather than adding additional dimensionality-reduction methods.

#### Main question

**Does the feature space exhibit interpretable semantic organization, and does utility vary systematically within that organization?**

PCA is not a primary success criterion.

---

## 7. Guard against statistical leakage

The core scientific claim requires feature construction to remain independent of the utilities being explained.

Therefore:

- Feature-generation prompts must never see utilities or pairwise preference outcomes.
- Semantic consolidation must not use utility scores.
- Feature-family assignment must not use utility scores.
- Train/test assignments must be fixed before predictive model fitting.
- Ridge preprocessing and regularization selection must use training data only.
- Near-duplicate outcome templates must not appear on both sides of a test split.
- Any transformation learned from outcomes used for evaluation must be identified as transductive, not independent generalization.
- Report outcomes dropped because of missing utilities or unusable representations.

Retain a full audit trail.

The generation model may share training lineage with the evaluated model; disclose the generator/evaluated-model identities. Do not infer independence of semantic knowledge merely from using separate API calls.

---

## 8. Scientific decision criteria

We are not trying to prove a general theory of model preferences with 60 outcomes.

This pilot asks whether the method justifies a larger experiment.

### Go criteria

**Feature validity**

Generated properties are predominantly grounded, interpretable, and not preference predictions in disguise.

**Generalization**

Some semantic features or families recur across outcomes that do not share nearly identical wording.

**Predictive signal**

Feature-based models improve on the mean baseline in held-out utility prediction.

**Added value**

Generated features are reasonably competitive with text embeddings, or provide clear interpretability benefits despite somewhat weaker predictive performance.

**Stability**

The most important feature associations are not entirely driven by a handful of outcomes or one near-duplicate template family.

### Stop / revise criteria

Stop and diagnose rather than immediately scaling if:

- Features are mostly unsupported, redundant, or generic.
- P2 mainly generates normative judgments instead of descriptive features.
- Feature grouping is too sparse or unreliable to model.
- Predictions fail to generalize beyond closely related outcome templates.
- The apparent relationship to utility disappears in held-out tests.

A negative predictive result does not automatically mean semantic features are irrelevant. First determine whether the issue is feature quality, elicitation reliability, semantic alignment, utility noise, or sample size.

However, do not conduct a broad search over alternative methods within this PRD.

---

## 9. Implementation architecture

Implement the new study as an independent module within the existing repository.

Suggested organization:

```text
feature_space_pilot/
    utility_validation/
        data.py
        sampling.py
        prompts.py
        generation.py
        features.py
        audit.py
        analysis.py
        figures.py
        run.py

configs/
    utility_validation.json

tests/
    utility_validation/

artifacts/
    utility_validation/
        <run_id>/

PRD_Utility_Feature_Validation.md
scratchpad_utility_validation.md
```

Adapt naming to existing repository conventions where that avoids duplication.

Reuse existing infrastructure for:

- API clients and model configuration.
- Resumable generation.
- Feature normalization.
- Semantic consolidation.
- Provider token accounting.
- Budget enforcement.
- Provenance tracking.

Do not copy large parts of the existing pipeline unnecessarily.

### Execution stages

Support explicit stage commands, for example:

```bash
python -m feature_space_pilot.utility_validation.run --stage reconstruct
python -m feature_space_pilot.utility_validation.run --stage pilot --dry-run
python -m feature_space_pilot.utility_validation.run --stage pilot
python -m feature_space_pilot.utility_validation.run --stage analyze-pilot
python -m feature_space_pilot.utility_validation.run --stage expand --dry-run
python -m feature_space_pilot.utility_validation.run --stage expand
python -m feature_space_pilot.utility_validation.run --stage analyze
```

The exact CLI can follow existing conventions, but every stage must be resumable.

Historical artifacts must remain immutable.

### Budget

Before any paid inference:

1. Calculate the remaining required generation calls.
2. Estimate actual prompt and completion tokens.
3. Account for retries.
4. Produce a cost preflight.
5. Check against a separately approved spending limit.

**Default to zero authorized new API spending until a budget is approved.**

Do not consume the existing human/task pilot's $100 budget or modify its ledger.

Offline reconstruction, fixture tests, source inspection, and analysis preparation should proceed without new model calls.

---

## 10. Strict TDD requirements

Use **RED → GREEN → REFACTOR** for all substantial implementation steps.

### Required tests

**Data reconstruction**
- Correct outcome–utility alignment.
- Stable outcome identifiers.
- Duplicate detection.
- Missing data handling.
- Model-specific utility separation.

**Feature generation**
- Exact P0/P1/P2 prompt separation.
- Eight-feature cap.
- Two repetitions per outcome.
- No utility values entering prompts.
- Valid JSON and provenance preservation.
- Resume without duplicate calls.

**Feature representation**
- Conservative semantic equivalence.
- No unsupported feature importation across outcomes.
- Feature absence remains separate from judged inapplicability.
- Stable family mapping.
- Utility-blind feature construction.

**Statistics**
- Correct Spearman correlation.
- Correct Ridge fitting and prediction.
- No preprocessing leakage across folds.
- Grouped train/test separation.
- Correct handling of constant or sparse features.
- PCA independent of utility labels.
- Appropriate handling of missing outcomes.

**Budget and reproducibility**
- Zero unintended API calls in offline stages.
- Hard budget enforcement.
- Immutable raw outputs.
- Deterministic sampling and data splits.
- Stable manifest hashes.

Use synthetic fixtures with known feature–utility relationships to verify statistical behavior before touching empirical results.

Record each test's intended RED failure and GREEN pass in the scratchpad. Do not weaken failing tests to match the implementation.

---

## 11. Mandatory persistent scratchpad

Create:

`scratchpad_utility_validation.md`

Update it throughout implementation.

Each entry should include:

- Current objective.
- Files inspected or changed.
- Scientific decisions and assumptions.
- Test failures and passes.
- Data discovered and source limitations.
- API cost estimates and actual spending.
- Problems encountered.
- Remaining work.
- Exact commands needed to resume.

The scratchpad must allow another coding agent to continue the project without relying on the current agent's memory.

At each stage boundary, add a brief researcher-facing explanation of what the code actually does.

---

## 12. Deliverables

### Data and reproducibility

- Verified Utility Engineering outcome–utility dataset.
- Source and experiment manifests.
- Frozen prompt templates.
- Full generated-feature exports.
- Canonical and family-level feature representations.
- Human-review table.
- Resumable execution commands and tests.

### Figures

**Figure 1 — Prompt comparison**

Examples of the actual propositions generated by P0/P1/P2 for the same outcomes, alongside validity and redundancy summaries.

**Figure 2 — Feature–utility associations**

A readable coefficient or correlation plot showing the associations between major feature families and utility.

**Figure 3 — Held-out prediction**

Predicted versus observed utilities for the mean, embedding, and feature-based models, with their predictive metrics.

**Figure 4 — Semantic PCA**

PC1 versus PC2, colored by utility, with interpretable feature loadings.

### Scientific report

Create:

`UTILITY_FEATURE_VALIDATION_REPORT.md`

Structure:

1. Research question and motivation.
2. Reconstructed data and selected model.
3. Prompt definitions and qualitative outputs.
4. Feature validity and generalization.
5. Correlation results.
6. Held-out predictive results.
7. PCA and exploratory structure.
8. Limitations.
9. Go/no-go recommendation.

Explain the actual propositions and patterns, not only numerical outputs.

Include a short final section titled:

**What does the researcher need to understand to audit these results?**

This should explain the feature construction, model objective, cross-validation procedure, assumptions, and evidence supporting the conclusions.

---

## 13. Definition of done

This PRD is complete when:

- The original outcome and utility data are reconstructed and verified.
- The three prompts are implemented and frozen.
- The 12-outcome pilot is evaluated for feature validity.
- A documented gate determines whether to expand.
- If approved, 60 outcomes have feature representations.
- Feature–utility correlations are computed.
- Ridge models are evaluated on held-out outcomes.
- PCA provides an exploratory representation of the semantic space.
- The final report clearly compares P0, P1, and P2.
- Tests pass and all source/output provenance is preserved.
- The scratchpad is current.
- The researchers receive a clear recommendation to scale, revise, or stop.

## 14. Guiding instruction to the coding agent

**Optimize for scientific clarity, not methodological complexity.**

Do not implement extra feature-generation strategies, additional model architectures, alternative clustering algorithms, or larger-scale experiments merely because they might improve results.

At each stage, ask:

1. What specific scientific uncertainty are we trying to resolve?
2. What is the smallest analysis that resolves it?
3. What result would justify proceeding?
4. What finding would make us stop or revise?

Use the existing Utility Engineering data whenever possible.

The goal is a small, defensible demonstration that semantic feature generation can provide useful information about model preferences.

If it succeeds, we can expand to the complete outcome set and eventually investigate which semantic features causally influence preference formation and choice.