# Running and reviewing the taxonomy amendment

The [researcher handoff](../reports/UTILITY_TAXONOMY_AMENDMENT_V2_HANDOFF.md) and [current appendix](../reports/APPENDIX_METHOD_VALIDATION_WITH_TAXONOMY_AMENDMENT_V2.md) describe the completed offline revision. This is an exploratory interpretation of frozen predictions, not a new predictive experiment. The original taxonomy and every predictive result remain historical artifacts.

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.taxonomy_amendment verify
.venv/bin/python -m feature_space_pilot.utility_validation.taxonomy_amendment report
.venv/bin/python -m pytest -q
```

Configuration: [utility_taxonomy_amendment_v2.json](../../configs/utility_taxonomy_amendment_v2.json). Outputs: [artifact index](../../artifacts/utility_taxonomy_amendment_v2/ARTIFACT_INDEX.md).

The annotation seal records prior contribution exposure and the absence of new independent/human validation. Never claim full investigator blindness or call deterministic replay inter-rater agreement. Existing Sol/Luna agreement covers epistemic judgments only. For independent review, give a reviewer the [codebook](../reports/SEMANTIC_TAXONOMY_V2_CODEBOOK.md) and [blank packet](../../artifacts/utility_taxonomy_amendment_v2/review/blinded_independent_review_packet.csv), before showing results. The separate key supports later matching. No new independent review has been collected.

There are four separate class-accounting ledgers: domains, domain/event combinations, epistemic support and local polarity. Each conserves the full prediction with its original intercept. Do not add ledgers or interpret their conditional means as intrinsic utility, causal effects or GPT-4o's internal categories. Keep all uncodable, ambiguous, speculative and contradictory source records; any supported-only table is a descriptive subtotal with original weights, not a changed model.

Code/rule changes after sealing require a new run/version and exposure disclosure. Do not reopen completed experiments, regenerate embeddings, retrain/retune regressions, inspect utility for method selection, alter V120 evaluation or begin task preferences. This amendment uses no API calls and costs $0.
