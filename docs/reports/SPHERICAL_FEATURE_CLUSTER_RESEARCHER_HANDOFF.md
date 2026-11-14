# Researcher handoff: spherical feature clusters

Current result: **inconclusive for reusable evaluative relations**, with recognizable topical cores and sparse same-analyst directional examples. Read the [appendix](APPENDIX_CLUSTER_DISCOVERY.md), [methods](CLUSTER_METHODS_AND_VALIDITY.md) and [offline atlas](../../artifacts/utility_spherical_feature_clusters_v1/cluster_atlas.html). This supplements existing work; no v1/v2 taxonomy or previous appendix is overwritten.

## Reproduce and verify

From the repository root:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters verify
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters replay
.venv/bin/python -m feature_space_pilot.utility_validation.spherical_feature_clusters report
.venv/bin/python -m pytest -q
```

Stages, in order: `audit`, `groups`, `cluster`, `bootstrap`, `packets`, text-only same-analyst decisions, `seal`, `attribute`, `report`, `verify`, `replay`. The text-review decision artifact is required; it is not auto-generated truth. Closed semantic stages refuse changes after the seal. To change rules/K/labels, make a new version and preserve this one. No automatic paid work or external model call exists. The CLI fixes BLAS thread count to one for deterministic numeric replay.

Config: `configs/utility_spherical_feature_clusters_v1.json`. Source paths and hashes: `audit/source_manifest.json`; raw sources remain canonical. MPNet revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`, dimension 768. Original D60 vectors replace corresponding native rows by generation/list provenance; V120 rows follow the sealed validation manifest. 2,827 occurrences survive exactly once. No copied source dataset, new embedding, utilities, preference fit or source taxonomy used for discovery.

## Parameters and why they were chosen

K=30 primary, K=15/60 sensitivities, 20 fixed starts each; K and seeds were declared before current results, not selected for R² or favorable names. Exact-text groups have equal weight; native and outcome-equal variants each have 20 starts. Cosine-aware initialization, max-dot assignment, normalized-sum centroid update, logged deterministic empty reseeds/ties, tolerance1e−10, max300 iterations. Best primary seed11007, cosine objective555.960659. The native-variant generic `weights` label is clarified in `report/METADATA_CLARIFICATIONS.json`: it is equal per raw input row, not per unique group. No numerical output was revised.

Forty whole-D60-outcome resamples, 20 starts each, track outcome multiplicities/categories and shared-group matching. Bootstrap ARI/NMI 0.497/0.729; seed ARI 0.494; only 3/30 clusters clear both .70 agreement screens. Different-K IDs can split/permutate. Cluster support is at least eight encoded outcomes/four categories for rankings; below three categories, intervals unresolved. These checks do not validate psychological meaning.

## Equivalence, opposition and review

900 D60 exact groups from944 occurrences, no nonidentical merges, no chains. All1,893 cosine-neighbor suggestions remain unverified; do not call them paraphrases. Full sentence/context, participant, modality and quantity distinctions remain. Identical standalone strings can still omit contextual roles. V120 exact matches use frozen D60 rules; novel texts project to unchanged D60 centers.

The same analyst read150 representative/random/edge records,32 equivalence suggestions and15 opposition pairs. The initial13-pair nearest-neighbor screen was archived before expansion to exhaustive explicit within-cluster direction screens. Four direction contrasts remain (three correlated biodiversity variants, one motivation variant), plus eleven negative/ambiguous controls. No independent/human validation or new agreement estimate exists. Give a future reviewer only the blank result-masked packet and separate instructions/key, not the readout-containing atlas. Prior investigator contribution exposure is disclosed; the seal does not restore human blindness.

The explicit semantic axis is not a desirability judgment. More biodiversity/motivation is not assumed preferable; local evaluative ordering remains unresolved. Cause/prevent, participant, modality and count differences cannot be normalized away. Compatible spending claims are not logical opposites. Candidate-search recall is unknown.

## Exact attribution and interpretation

All5,654 existing native sentence/model contributions remain unchanged. Native D60 retains each category-held-out fit; V120 retains the one D60-trained fit. Original intercept plus all30 cluster sums reconstructs360 predictions within 8.43e-14. PCA-minus-mean differences reconstruct within 8.11e-14. All zero-member clusters remain explicit as absent representation, not false properties. Cluster means are conditional and not unique causal contributions.

Pair differences use a common frozen final-D60 readout for both texts. D60 values under that fit are auxiliary, not its OOF prediction. Differences are reference-invariant; native original reference/weights never change. Shared-anchor totals and pair sensitivities under30 correlated D60 fits are not30 replications. All4 local directional differences are positive in both models, but three share one sentence and neither family has within-category contrasts across three source categories. Context/beneficiary/modality confounding remains. No general evaluative relation is confirmed.

## Deliverables and limitations

`cluster_atlas.html` is standalone/searchable, with cohort/search filters, all original contexts/IDs, representative/edge members, review status and optional native readouts; JSON is provided. F1 reports geometry/stability, F2 both models/all30 clusters with support/uncertainty, F3 every audited pair and insufficient cross-topic evidence. Each figure has editable SVG/PDF/PNG and stable source tables. Complete contributions, all outcome allocations, PCA/mean differences, fold sensitivity, relation/contrary tables and source hashes are retained. See `ARTIFACT_INDEX.md`.

Scientist teach-back: explain why unit inputs alone do not make Euclidean k-means spherical; why exact strings are a fallback rather than validated contextual equivalence; why topics can contain opposite predicates; why native contribution sums preserve predictions; why pair differences require one readout and are reference-invariant; why shared sentences/categories/folds do not create independent replications. If these distinctions cannot be maintained, use the negative result rather than generalizing evaluative features.

All prior scientific hashes are checked (36,994 files; only OS `.DS_Store` metadata excluded). This includes the initial 8,968-file snapshot, 2,563 verified inherited historical pins and a separately dated later inventory of 25,463 other pre-existing artifacts; the latter is not claimed as the initial snapshot. The original appendix remains an exact prefix of a separate combined copy. Prior budget ledgers, metrics and the lack of prospective B0 advantage over raw text remain unchanged. Additional paid spend **$0**; zero preference refits, R² optimization or actual task-preference experiments.


## Final verification

The complete suite passed **545 tests**, with one existing undefined-correlation warning. All 26 new targeted tests passed. All 900 spherical initializations and 40 outcome resamples replayed with zero numerical difference; all 360 predictions reconstruct within 8.43e−14. All three figures were visually inspected; eight actual-script atlas control/DOM smoke checks passed (not a full-browser visual validation). The artifact manifest closes this version; subsequent report commands verify existing files rather than overwrite rendered metadata.
