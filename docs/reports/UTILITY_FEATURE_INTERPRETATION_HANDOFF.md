# Researcher handoff: utility-predictive semantic properties

The original appendix and its negative results are unchanged. The new integrated copy is `docs/reports/APPENDIX_METHOD_VALIDATION_WITH_FEATURE_INTERPRETATION.md`; its original appendix prefix is byte-identical. The standalone subsection and Figure E are additional outputs, not revisions to historical validation.

## Exact commands (repository root)

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation verify
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation replay
.venv/bin/python -m feature_space_pilot.utility_validation.feature_interpretation report
.venv/bin/python -m pytest -q
```

Full stage sequence is `audit`, `draft`, `seal`, `contributions`, `classes`, `topic`, `review`, `report`, `verify`. `seal` requires the saved target-blind review decisions and exact draft hash. Do not revise frozen labels based on signs. The original three drafts and correction history are retained. Missing source dependencies cause failure; no alternative model is fitted.

## Model identity and algebra

Final model parameters: [{"model": "B0", "k": 10, "alpha": 0.1}, {"model": "baseline_mean", "k": null, "alpha": 10.0}]. B0 uses ten feature-level PCs, alpha .1; feature mean uses the original standardized 768-coordinate Ridge, alpha 10. D60 uses each outcome's saved category-held-out fit; V120 uses the one full-D60 fit. Never replace a D60 OOF fit with the final model or compare arbitrary PC numbers across folds.

Read the subsection equations and `contributions/frozen_directions.json`: coefficients are divided by fitted scales, mapped through the actual retained axes, and the intercept is adjusted for both fitted centers and reference. Feature weights remain exactly 1/n. Reference changes require an intercept correction. Additive multi-label accounting uses 1/L; neutralization uses full membership, changes no weights and has no causal behavioral interpretation.

Reconstruction maximum: 8.4432461022743155e-14. The full native proposition table has 5,654 model/sentence rows, with provenance and no extreme-value filtering. D60 anchor stability has 30 correlated fits per model. Category blocks—not individual features or model folds—define uncertainty. Sparse class intervals remain unresolved. Zero encoded contribution is not false property applicability.

## Reading the result

Theoretical assessment is a mixture with unresolved separation of evaluation and topic. There is within-category information and several cross-category class patterns, but lexical coverage is partial, systematic coding error is not in bootstrap intervals, and V120 reuse is descriptive post-validation. Existing Sol/Luna judges only check prior support/kind, not the new themes. No human validation.

Feature scores correlate even though raw coefficient vectors are nearly orthogonal. Inspect `classes/mean_coordinate_scaling_diagnostic.csv` and `score_geometry_diagnostic.json`; large inverse-scale weights on nearly constant coordinates dominate Euclidean norms. This post hoc numerical diagnosis does not remove coordinates or select a new model. The PCA residual geometry is not a causal account of the reported performance difference.

## Data and preservation

Targets are existing paper GPT-4o `utility_mean` values. `audit/target_reuse.json` records their hash and descriptive reuse; the old one-time target-access log is unchanged. `audit/preservation.json` contains all prior file hashes; `semantic/annotation_seal.json` protects labels/rules/review decisions before contribution calculations. Source arrays are reused exactly, with original D60 native vectors substituted as required by the frozen prediction pipeline; no embeddings are regenerated.

No API calls or additional expense. No model training, tuning or preference collection. All exceptions and negative/mixed patterns remain in source tables. Do not promote the feature-mean model, change the V120 split, or reinterpret these regression contributions as GPT-4o's internal representations or causal preferences.

## Taxonomy amendment v2 — current handoff

The preceding handoff describes the preserved v1 interpretation. Its taxonomy section is superseded for current use by the [v2 researcher handoff](UTILITY_TAXONOMY_AMENDMENT_V2_HANDOFF.md), [revised integrated appendix](APPENDIX_METHOD_VALIDATION_WITH_TAXONOMY_AMENDMENT_V2.md), [codebook](SEMANTIC_TAXONOMY_V2_CODEBOOK.md) and [literature rationale](SEMANTIC_TAXONOMY_V2_LITERATURE.md). Original bytes of this living handoff were snapshotted before the amendment; all completed v1 experiment artifacts remain unchanged.

V2 documents a 116-proposition, 58-group discovery sample, individual open-code memos and 20 corpus-led domains. It separately preserves causal direction, participant roles, epistemic status and narrowly justified local polarity, with 1,064 uncodable and 345 ambiguous cases. The new taxonomy is **post-exposure exploratory**: the analyst had seen v1 contributions. Revised labels were sealed before revised summaries, but no new independent thematic or human validation was collected. The existing Sol/Luna audit concerns prior epistemic status only. A result-masked reviewer packet is supplied; new thematic consistency/validity remains unestimated.

All 360 predictions and 5,654 sentence/model contributions are unchanged. Four separate revised class ledgers reconstruct them within 8.43e−14. Figure E2 and complete revised tables accompany the amendment; original Figure E and all negative predictive results remain intact. A pinned Finder `.DS_Store` mismatch is disclosed without excepting any scientific file. Additional spend is $0; no model retuning, changed V120 evaluation or task-preference experiment occurred.
