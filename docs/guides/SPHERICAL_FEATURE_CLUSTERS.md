# Offline spherical feature-cluster analysis

Read the [appendix](../reports/APPENDIX_CLUSTER_DISCOVERY.md), [methods/validity report](../reports/CLUSTER_METHODS_AND_VALIDITY.md) and [researcher handoff](../reports/SPHERICAL_FEATURE_CLUSTER_RESEARCHER_HANDOFF.md). Open the [standalone atlas](../../artifacts/utility_spherical_feature_clusters_v1/cluster_atlas.html) directly in a browser; it needs no server or network. Search original text, outcomes/categories or feature IDs, filter D60/V120 and optionally show frozen readouts.

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters verify
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters replay
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters report
.venv/bin/python -m pytest -q
node scripts/check_spherical_cluster_atlas.mjs
```

Configuration: [utility_spherical_feature_clusters_v1.json](../../configs/utility_spherical_feature_clusters_v1.json). Complete artifacts: [index](../../artifacts/utility_spherical_feature_clusters_v1/ARTIFACT_INDEX.md).

The completed sequence is audit → exact groups → D60 spherical fits → outcome bootstrap → text-only semantic review → semantic seal → frozen attribution → reports/replay. Independent equivalence review was unavailable, so only normalized-identical strings are grouped; all nonidentical neighbors remain suggestions. No source taxonomy constrains clustering. K=30 is primary; K=15/60 and native/outcome-weighted K=30 fits are prespecified sensitivities. A new method/annotation revision needs a new run, not an edit to the sealed artifacts.

Current decision is **inconclusive for reusable evaluative relations**. Independent semantic validity is unresolved. The same analyst previously saw earlier utility results; computational separation does not restore human blindness. Do not give a future blinded reviewer the atlas, which includes optional readouts; use the separate [blank pair packet](../../artifacts/utility_spherical_feature_clusters_v1/review/independent_blinded_pair_packet.csv).

Every original occurrence and contribution is preserved. Cluster sums plus the original reference intercept reconstruct all 360 predictions. Pair readout differences use one frozen model for both sides; native D60 OOF contributions remain separate. No preference model is fitted, R² optimized, new utilities estimated or actual task-preference experiment begun. New API expense is $0.
