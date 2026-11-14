# Interpreting utility-predictive semantic features

This is an offline interpretation of the existing MPNet B0 feature-PCA and feature-mean Ridge models. It uses the original C8×2 propositions and the paper's released GPT-4o utility means. It does not fit, tune or choose a model, generate new features, call an API, or collect preferences.

- [New subsection](../reports/SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md)
- [Integrated appendix, with original text preserved](../reports/APPENDIX_METHOD_VALIDATION_WITH_FEATURE_INTERPRETATION.md)
- [Researcher handoff](../reports/UTILITY_FEATURE_INTERPRETATION_HANDOFF.md)
- [Persistent scratchpad](../notes/scratchpad_utility_feature_interpretation_v1.md)

The run is `artifacts/utility_feature_interpretation_v1/`, configured by `configs/utility_feature_interpretation_v1.json`. The original appendix remains unchanged. All new interpretation is post-validation and descriptive.

## Reproduction

Run from the repository root with the existing `.venv`:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation verify
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation replay
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation report
.venv/bin/python -m pytest -q
```

Full stage order is `audit`, `draft`, recorded blind review, `seal`, `contributions`, `classes`, `topic`, `review`, `report`, `verify`. Once sealed, draft coding is closed; labels cannot be revised to match contributions. Missing original models/arrays stop analysis rather than trigger replacement fitting. The existing saved arrays are sufficient: no transformer inference environment or download is required for this study.

## Output map

| Directory | Contents |
| --- | --- |
| `audit/` | Preserved source hashes, original feature receipt crosswalk, exact released target reuse |
| `semantic/` | Blind corpus, archived coding drafts, taxonomy, mapping, review decisions, annotation seal and limited independent-judgment audit |
| `contributions/` | Every signed native contribution, references/directions/intercepts, all outcome decompositions, positive/negative tails and D60 fold stability |
| `classes/` | Fractional and full-membership accounting, complete class estimates, neutralization, contrary examples, PCA/mean differences and scaling diagnostics |
| `topic/` | All same-category pairs, within-category associations, broad-topic coverage, covariance and topic/direction accounting |
| `figures/` | Publication-ready Figure E in editable SVG, PDF and PNG |
| `report/` | Subsection, figure source rows/category codes, caption, coding definitions, handoff and versioned publication manifests |
| `verification/` | RED/GREEN history, tests, replay and delivery checks |

The 12-theme lexical taxonomy is partial and AI-assisted, with explicit uncoded/ambiguous cases. Composite classes preserve relation/object/negation markers; original actor, beneficiary, modality and scope remain inspectable. They are broad coding strata, not fully resolved logical predicates or independently human-validated feature classes. No historical 23-family coding is reused.

Contributions sum to original predictions with the fitted scaler, PCA center, intercept and 1/n weights accounted for. D60 uses actual held-out-fold models; V120 uses the single D60-trained model. Reference substitution keeps the original weights and has no causal interpretation for GPT-4o's preferences. Category blocks define uncertainty; folds are correlated and uncoded properties are not false properties.
