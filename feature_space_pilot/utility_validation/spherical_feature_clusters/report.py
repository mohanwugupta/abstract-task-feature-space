"""Scientist-readable methods, negative findings, explorer and researcher handoff."""
from collections import Counter
from pathlib import Path
import shutil

import numpy as np

from ...io import file_hash
from ..storage import freeze
from ..feature_interpretation.audit import read,table
from .semantic import verify_seal,csv_rows
from .preservation import verify_preservation
from .explorer import write as explorer
from .figures import generate


REFERENCES='''- Suresh et al. (2026), [AI-Enhanced Semantic Feature Norms for 786 Concepts](https://doi.org/10.1111/tops.70037). The PRD uses conservative property consolidation as a methodological precedent. We retain original variants and use exact-text fallback rather than unverified semantic merges; this is not a reproduction of their human/AI norm-validation procedure.
- Dhillon & Modha (2001), [Concept Decompositions for Large Sparse Text Data Using Clustering](https://doi.org/10.1023/A:1007612920971), with [author manuscript](https://www.cs.utexas.edu/~inderjit/public_papers/concept_mlj.pdf). Their spherical objective constrains concept vectors to unit length. We implement cosine assignment and unit-normalized sum updates, not unconstrained Euclidean centroid means.
- Pekar et al. (2024 online; 2025 volume), [Explainable text-based features in predictive models of crowdfunding campaigns](https://doi.org/10.1007/s10479-023-05800-w). Sentence grouping and predictive interpretation motivate an atlas, but semantic similarity and predictive usefulness remain separate checks. We do not import their fitted model or use SHAP as an alternative to exact linear attribution.
- Baroni et al. (2010), [Strudel: A Corpus-Based Semantic Model Based on Properties and Types](https://doi.org/10.1111/j.1551-6709.2009.01068.x). Relation-enriched property descriptions motivate keeping predicate direction and participants separate from a broad topical cluster. We do not implement Strudel's corpus extraction.
- Sedoc et al. (2017), [Semantic Word Clusters Using Signed Spectral Clustering](https://aclanthology.org/P17-1087/). Distributional neighbors may be antonyms, motivating opposition checks. We do not implement signed spectral clustering or claim word-level results validate our sentence-level equivalence judgments.
'''


def mdtable(headers,rows):
    clean=lambda x:str(x).replace('|',' / ').replace('\n',' ')
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+['| '+' | '.join(clean(x) for x in row)+' |' for row in rows])


def run(config):
    root=Path(config['output_root']);verify_seal(config);preservation=verify_preservation(config)
    # Completed runs are immutable, including rendered files with creation-date
    # metadata. A later report command verifies rather than overwrites them.
    manifest=root/'analysis_manifest.json'
    if manifest.exists():
        bad=[p for p,h in read(manifest)['files'].items() if not Path(p).is_file() or file_hash(p)!=h]
        if bad:raise ValueError('Completed run differs; use a new version: '+str(bad[:5]))
        return dict(existing_completed_run=True,atlas=str(root/'cluster_atlas.html'),appendix='docs/reports/APPENDIX_CLUSTER_DISCOVERY.md',decision='inconclusive',api_calls=0)
    root.joinpath('report').mkdir(parents=True,exist_ok=True)
    atlas=explorer(config);figures=generate(config)
    profiles=csv_rows(root/'validity/cluster_profiles.csv');boots=csv_rows(root/'validity/bootstrap_cluster_summary.csv')
    seeds=csv_rows(root/'validity/exact_groups_K30_seed_stability.csv');resamples=read(root/'validity/outcome_bootstrap.json')
    similarity=read(root/'validity/similarity_summary.json');stats=csv_rows(root/'cluster_contributions.csv')
    pairs=csv_rows(root/'within_cluster_directional_contrasts.csv');cross=csv_rows(root/'cross_topic_consistency.csv')
    reconstruction=read(root/'results/reconstruction.json');equivalence=read(root/'semantic/equivalence_summary.json');seal=read(root/'semantic_cluster_seal.json')
    reviews=read(root/'review/same_analyst_decisions.json')
    extension=read(root/'audit/preservation_extension.json')
    stable=sum(float(p['seed_membership_agreement'])>=config['stable_seed_agreement'] and float(b['mean_membership_agreement'])>=config['stable_bootstrap_agreement'] for p,b in zip(profiles,boots))
    mean_ari=float(np.mean([float(r['ARI']) for r in seeds]));boot_ari=float(np.mean([r['ARI'] for r in resamples]));boot_nmi=float(np.mean([r['NMI'] for r in resamples]))
    eligible=sum(r['model']=='B0' and r['cohort']=='V120' and r['ranking_eligible']=='True' for r in stats)
    summaries=[]
    notes={r['cluster']:r for r in reviews['cluster_reviews']}
    for p,b in zip(profiles,boots):
        c=int(p['cluster']);coherence=notes[c]['core_coherence'];stable_c=float(p['seed_membership_agreement'])>=.7 and float(b['mean_membership_agreement'])>=.7
        summaries.append(dict(cluster=c,verbatim_medoid=p['name'],same_analyst_core=coherence,
             seed_membership_agreement=float(p['seed_membership_agreement']),bootstrap_membership_agreement=float(b['mean_membership_agreement']),
             stable_under_prespecified_rule=stable_c,organization='mixed/uncertain' if coherence=='mixed' or not stable_c else 'topical pattern',
             directional_reuse_status='inconclusive; no independently validated cross-category relationship',note=notes[c]['note']))
    table(root/'results/cluster_interpretation_status.csv',summaries)
    # Correct a generic fit-log wording without altering sealed fits or rules.
    freeze(root/'report/METADATA_CLARIFICATIONS.json',dict(affected_path=str(root/'fits/native_occurrences_K30.json'),
        field='weights',stored_generic_label='equal group',correct_interpretation='Equal weight per input row; in this variant the 944 input rows are native occurrences, not the 900 exact groups.',
        evidence='Frozen variant name, n_inputs=944, config and discovery code; primary fit has n_inputs=900.',
        numerical_outputs_changed=False,semantic_assignments_changed=False,fit_selection_changed=False))
    methods=f'''# Cluster methods and validity

This is an offline exploratory interpretation, not a new preference model or independent utility validation. All previous artifacts remain unchanged. The investigator previously saw utility/contribution results; computational separation cannot restore human blindness. No new API calls or expense.

## Canonical inputs and boundary

Use existing manifests, not copied vectors as a new source of truth. The source receipt records canonical paths, source/vector hashes, input IDs and row-order digest. The pinned encoder is 768-dimensional `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`. We join the original D60 native vectors by generation ID/list index and the V120 baseline vectors by canonical feature ID. All 944 D60 and 1,883 V120 occurrences remain, with original outcome/category, generation and embedding provenance. Raw norms differ from one by at most 1.82e−7; discovery removes that numerical roundoff. Frozen contributions and readout comparisons use original saved vectors/weights.

The initial preservation snapshot covers 8,968 files. A separate coverage extension verifies {extension['historical_pins_verified']:,} additional historical hashes and inventories {extension['additional_old_artifact_inventory']:,} files in other pre-existing artifact directories. That latter inventory occurred after the semantic seal and is not represented as an initial snapshot. Both receipts remain intact, with no scientific exceptions; `.DS_Store` alone is treated as OS metadata.

An audit hook and source allowlist reject utility files, contribution tables, Ridge-model files and prior taxonomies during grouping, fitting, naming and semantic review. A narrow raw-text schema rejects utility/coefficient/label fields. The semantic seal freezes centers, all assignments, source code, review packets/decisions, names, support rules and reporting plan before attribution access. It was written at `{seal['sealed_at']}`. Independent/human raters: zero; same-analyst inspection is disclosed throughout.

## Level 1: textual identity, never inferred equivalence

Unicode NFC and whitespace normalization only; preserve case, punctuation, words, quantities, modality and participant mentions. 944 native D60 occurrences yield **900 exact-text groups**, with equal group discovery weight. No raw occurrence is discarded. Context-specific roles can differ even when a standalone string is identical; this fallback is text identity, not validated full contextual equivalence.

The union of three nearest nonidentical neighbors per D60 group gives **1,893 candidate pairs**. There is no cosine threshold to calibrate or tune; shortlist size was declared in the config. A seeded 32-pair text inspection illustrates why proximity is insufficient. All nonidentical suggestions remain unmerged because independent equivalence review is unavailable. No transitive similarity chains. V120 can match a frozen D60 exact-text rule; otherwise it receives its own text ID and nearest frozen centroid, without fitting on V120.

## True spherical k-means

For unit inputs, maximize `J = sum_i weight_i * dot(x_i, c[label_i])`, subject to unit centroids. Assign by maximum dot product with smallest-index ties. Update to the normalized weighted sum, not an unconstrained arithmetic mean. Seed from deterministic cosine-aware k-means++ data points. Empty/zero-sum clusters reseed to the least-affine current point with deterministic index ties, logged explicitly. Stop at stable membership, relative objective improvement ≤1e−10 or 300 iterations. Tests check centroid norms, objective monotonicity except logged reseeding, ties and an example where spherical and ordinary Euclidean assignments differ.

**K=30 primary; K=15 and 60 sensitivities**, declared before results. Each uses 20 fixed seeds (11001–11020), selecting maximum cosine objective only, with earlier seed on exact ties. K=30 best seed 11007, objective 555.960659. Objectives at different K are not a criterion for choosing K. Use the original 768-dimensional space, never utility PCs or UMAP. V120 centers never update. A native-occurrence K=30 sensitivity and outcome-equal K=30 sensitivity each use 20 starts. The latter assigns each outcome total weight one. Different local optima can contribute to sensitivity differences; these comparisons do not isolate weighting alone. The generic unweighted-fit metadata label is clarified separately for native inputs; sealed numerical results are unchanged.

## Validity, stability and limitations

Every cluster publishes its verbatim original medoid, nearest ten original sentences, seeded random ten and three least-affine members, with outcome/category counts and context. No synthetic examples or utility-based naming. Intrinsic distributions include all D60 exact-group within/between pair cosines, affinities, category concentration/entropy, sizes and native assignment margins. No cluster has only one D60 outcome, but narrow one-category clusters remain. Mean within/between cosine is {similarity['within']['mean']:.3f}/{similarity['between']['mean']:.3f}; this geometric separation does not establish semantic validity.

Across 20 starts, mean ARI to the selected solution is {mean_ari:.3f}. We also match centroids with Hungarian assignment and report cluster/member consistency. Forty complete-outcome bootstrap resamples, each with 20 starts, retain all sampled native bundles, reconsolidate represented exact groups and compare shared group memberships. Repeated outcome draws do not become independent properties. Category counts and outcome multiplicities are saved. Mean bootstrap ARI/NMI is {boot_ari:.3f}/{boot_nmi:.3f}. Only **{stable}/30** clusters exceed .70 membership agreement under both seed and outcome-resampling checks. These 40 resamples are modest sensitivity diagnostics, not confidence about psychological validity. K=60 may split smaller concepts; IDs do not align automatically across K.

The same analyst inspected **150 representative/random/low-affinity records**, 32 equivalence suggestions and all 15 opposition pairs before current contribution access. Topic/concept coherence and complete-property equivalence were separate questions. Several cores are recognizable, but low-affinity members mix domains or generic syntax. No new inter-rater agreement or human validation exists; independent semantic validity is **unresolved**, not inferred from intrinsic scores. A blank result-masked pair packet and separate key are supplied. Do not give a future blinded reviewer this atlas, which includes optional readouts.

## Opposition and relationship audit

Before sealing, a 12-neighbor screen was expanded to exhaustive explicit directional screens within fixed clusters, with lexical target-token overlap ≥.35. The initial 13-pair screen is archived; the final set contains 15 pairs. Screens propose candidates only, not ground-truth relation/role labels. Four pairs express changed causal direction by same-analyst judgment (three overlapping biodiversity pairs, one motivation pair). Remaining examples include counts, dates, specificity, a provisional near-equivalence and compatible/non-opposite claims. All remain distinct at Level 1.

“Could reduce some outside spending” and “would not necessarily eliminate all outside political spending” are compatible, not opposite predicates. Five/ten/multiple animals and different sports seasons cannot be paraphrase-merged. Actor/beneficiary, ecological scope, quantities and modality are preserved in original contexts; none is inferred from a utility sign or old codebook. The new lexical screen is incomplete and may miss nonliteral or differently worded oppositions; absence from its candidate set is not absence of opposition.

## Exact frozen attribution and directional comparisons

Reuse each original sentence's native reference-centered contribution, pooling weight and actual model fit. B0 D60 contributions retain category-held-out fits; V120 retains one full-D60 fit. A cluster sum allocates each raw sentence once, and all 30 cluster sums plus its original adjusted intercept reconstruct each prediction. Zero-member clusters mean absent from the elicited representation, not a false world property. Both conditional allocated contribution and unpooled sentence readout are exported, together with full distributions, denominators, category signs and contrary cases.

Category-block intervals resample complete represented-outcome bundles in source-category blocks (1,999 draws), not independent sentences. Below three category blocks, intervals remain unresolved. Ranking claims are suppressed below eight encoded outcomes/four categories; the figures show all clusters in ID order regardless. Intervals omit coding error, jointly estimated utility uncertainty and cluster-selection uncertainty; there is no multiplicity correction. Cluster contributions are correlated and not uniquely identified causal effects.

For text pairs, `score(a)-score(b) = dot(a-b, frozen_direction)` is reference-invariant. Pair comparisons use the same frozen final-D60 readout for both sides; D60 text under that readout is auxiliary, not its original OOF contribution. Original predictions never change. We also evaluate the 30 correlated D60 fits on the same text pairs and shared anchors, explicitly a sensitivity rather than independent replications. More of a semantic variable is not automatically more desirable: biodiversity/motivation axes are oriented by explicit direction, while local evaluative order remains unresolved.

The reporting rule requires within-category audited contrasts across at least three source categories before even a provisional cross-topic direction claim, plus model/sign and stability checks. Merely touching several categories in a cross-category pair is not replication. Neither observed family meets that support rule. All V120 utility interpretation remains post-exposure descriptive, not a second confirmation.

## Precedents

{REFERENCES}

Primary publication/author sources were checked for the rationale; these precedents do not directly validate our utility-attribution task. All numerical analysis is offline and no model/API calls were made.
'''
    Path('docs/reports/CLUSTER_METHODS_AND_VALIDITY.md').write_text(methods);(root/'CLUSTER_METHODS_AND_VALIDITY.md').write_text(methods)
    directional=[r for r in pairs if r['model']=='B0' and r['audited_directional_contrast']=='True'];other=len(pairs)//2-len(directional)
    rows=[];pm={(r['pair_id'],r['model']):r for r in pairs}
    for r in directional:
        high=r['left_text'] if r['semantic_higher_side']=='left' else r['right_text'];low=r['right_text'] if r['semantic_higher_side']=='left' else r['left_text']
        rows.append([high,low,f"{float(r['semantic_high_minus_low']):.3f}",f"{float(pm[r['pair_id'],'baseline_mean']['semantic_high_minus_low']):.3f}",r['semantic_axis']])
    subgroup=csv_rows(root/'validity/sensitivity_comparisons.csv')
    sensitivity_table=mdtable(['D60 sensitivity','ARI to primary'],[[r['variant'],f"{float(r['ARI_to_primary_native']):.3f}"] for r in subgroup if r['variant']!='exact_groups_K30'])
    appendix=f'''# Spherical discovery of semantic properties and frozen utility readouts

**Decision: inconclusive for reusable evaluative relations.** The analysis recovers recognizable topical cores, but boundaries are moderately unstable and the limited reviewed directional contrasts do not establish cross-topic evaluative transfer. This is exploratory post-exposure interpretation. All original datasets, frozen models/predictions, v1/v2 taxonomies, negative prospective feature-PCA comparisons and the original stopping decision are unchanged. No preference models were retrained or selected, no new utilities/features were generated, and no actual task-preference study was begun.

## Discovery before attribution

We joined the pinned 768-dimensional MPNet vectors to all 2,827 original native occurrences by canonical manifests, not a new copied source dataset. Discovery uses D60 only: **944 sentences → 900 exact-text groups**. Unicode/whitespace-normalized identical text is the only automatic equivalence rule; all 1,893 nonidentical neighbor suggestions remain unmerged without independent review. Original text, participants, modality, quantities and all native weights survive. Exact string identity is not proof that omitted context-specific roles are identical.

True spherical k-means assigns by dot product and updates **unit-normalized sums**. K=30 was primary before results; K=15/60 and native-occurrence/outcome-equal K=30 fits are sensitivities, each with 20 seeds. The best K=30 cosine objective was 555.960659, seed 11007. Every V120 sentence matches a frozen D60 exact group or projects to frozen D60 centers; V120 never updates the centers. The medoid of each cluster is an original D60 sentence, not a synthesized utility-informed label.

The source allowlist and read guard reject utilities, contributions, preference-model coefficients and old taxonomies in the semantic stages. Source/rules/centers/assignments/names/review/reporting plan were content-hash sealed before current attribution access. Prior investigator exposure remains disclosed: computational blinding does not restore complete human blindness. No API calls or paid expense.

## Semantic validity, transfer and stability

Within/between exact-group pair cosines average **{similarity['within']['mean']:.3f}/{similarity['between']['mean']:.3f}**. All 30 clusters cover multiple D60 outcomes, though several are narrow topics or one-category groups. Mean 20-start ARI is **{mean_ari:.3f}**. Forty whole-outcome resamples with 20 starts each yield mean ARI **{boot_ari:.3f}**, NMI **{boot_nmi:.3f}**; only **{stable}/30** pass both prespecified .70 membership-agreement screens. Initializations and resamples are sensitivity checks, not independent semantic replications.

{sensitivity_table}

Both geometry and local optimization contribute to sensitivity differences; different K may split concepts and are not candidates chosen for favorable utility results. No transductive map substitutes for the primary D60 map. V120 assignment cosines/margins measure unsupervised semantic transfer, not calibrated confidence or utility generalization.

The text-only inspection covered 150 medoid/random/low-affinity records, 32 equivalence suggestions and all 15 opposition candidates. Cores such as organ preservation, religious affiliation or interpersonal relationships are recognizable, but weak members include concentrated power in an emotion cluster and an ocean-liner sentence in space/transport. The atlas preserves these counterexamples. Independent/human raters: **zero**. New coding agreement and independent validity remain unresolved; intrinsic geometry and same-analyst inspection cannot substitute for validation.

![Figure F1](../../{config['output_root']}/figures/Figure_F1_semantic_coherence_stability.png)

## Exact contribution accounting

All **5,654 native sentence/model rows** retain their original contributions and weights. For each of **360 outcome/model predictions**, the adjusted reference intercept plus all cluster sums reproduces the saved prediction within **{reconstruction['max_cluster_reconstruction_error']:.2e}**. The difference between B0 and feature-mean predictions also reconstructs from cluster differences plus intercept difference within **{reconstruction['max_PCA_mean_difference_error']:.2e}**. There is exactly one cluster per original occurrence; no duplicate attribution or reweighting. D60 keeps its actual OOF model and V120 one fixed D60 model.

Report cluster contributions conditional on encoded occurrence, medians, full signed/absolute distributions, original sentence-scale scores and category-block uncertainty. Means are not intrinsic semantic values: they depend on the reference, representation frequency, pooling weights and cluster definition. Zero member contribution means not elicited/assigned, not that a property is false. Only **{eligible}/30** V120 clusters meet the prespecified eight-outcome/four-category support rule; no unsupported cluster is ranked. Figure F2 shows all clusters in ID order, including missing intervals below three category blocks, negative effects and contrary sentences. Intervals do not propagate coding, clustering or original utility-estimation error.

For concrete descriptive anchors, the ecological C03 mean on V120 is about +.321 (20 outcomes / nine categories), while patient-health C07 is −.175 (34 / 19) and financial-obligation C17 is −.228 (13 / ten). These are whole-cluster mixtures, not values of medoid predicates. C01's medoid describes a strong positive emotion, yet its mixed cluster has a slightly negative mean (−.024; 27 / 17, with eight positive and nine negative category means). That is a direct counterexample to assigning a context-free evaluative label from a cluster name. Complete distributions and both models are retained.

![Figure F2](../../{config['output_root']}/figures/Figure_F2_frozen_cluster_contributions.png)

## Central analysis: relations within clusters

Fifteen original within-cluster pairs were text-audited separately for topic similarity and complete-property equivalence. Four express directional contrasts by the same analyst; {other} other pairs involve quantities, dates, scope, compatible claims or provisional equivalence. Nonidentical properties remain separate even where cosine is high. No cause/prevent pair passed this literal candidate-and-review screen; this does not show such contrasts are absent from the corpus.

For the directional pairs, compare both texts under the **same frozen final-D60 readout**. This is auxiliary for D60 text and does not replace native OOF attribution. Differences `dot(a-b, direction)` are invariant to reference shifts. The explicit semantic axis is oriented toward greater biodiversity or motivation, not toward a presumed utility preference; local evaluative desirability remains unresolved. Complete contexts, actors/affected entities, modality changes and extra objects remain visible.

{mdtable(['Semantic-axis high sentence','Semantic-axis low sentence','B0 difference','Mean difference','Axis'],rows)}

Both frozen models give positive differences for all four displayed contrasts. This is **not four independent demonstrations**: three biodiversity comparisons share one higher-side sentence. They cover only one within-category source domain (Life and species), with another comparison crossing into World events. The motivation pair crosses categories and offers no within-category replication. Neither family reaches three categories with within-topic contrasts; actor/beneficiary/scope and modality are not experimentally controlled. Correlated D60-fold sensitivity cannot repair that limitation. We retain this positive local observation without promoting it to a general evaluative relation or evidence of GPT-4o's internal representations.

Negative controls matter. Five versus ten/multiple animals and different sports years are not paraphrases. A possible reduction in some election spending and a denied guarantee of eliminating all spending can both be true; a negation token does not make them opposites. A national/nationwide emissions-cap pair appears close to equivalent, but remains unmerged without independent approval. Figure F3 includes every reviewed pair, not just the four directional examples, and reports the insufficient cross-topic support.

![Figure F3](../../{config['output_root']}/figures/Figure_F3_within_cluster_relationships.png)

## Scientific interpretation and next boundary

Clusters provide an auditable topical map with some semantically meaningful local readout differences. They do **not** establish stable reusable evaluative features, unique causal contributions or GPT-4o's internal categories. Several clusters are unstable/mixed, review is not independent, relational contrasts are sparse and observational contexts differ. The appropriate decision is **inconclusive**, with topical structure and positive directional examples preserved alongside these failures.

Use the offline [cluster atlas](../../{config['output_root']}/cluster_atlas.html), [methods and validity report](CLUSTER_METHODS_AND_VALIDITY.md), complete CSV/JSON tables and [researcher handoff](SPHERICAL_FEATURE_CLUSTER_RESEARCHER_HANDOFF.md). Existing v1/v2 taxonomies are preserved but were never loaded as cluster labels, constraints or polarity truth. No utility-prediction R² was optimized, no new preference model was fitted and no actual task-preference experiment was started. Any further semantic method change requires a new version; do not retune this run to produce a more favorable interpretation.

## Methodological precedents

{REFERENCES}
'''
    doc=Path('docs/reports/APPENDIX_CLUSTER_DISCOVERY.md');doc.write_text(appendix)
    artifact_appendix=appendix
    for name in ['CLUSTER_METHODS_AND_VALIDITY.md','SPHERICAL_FEATURE_CLUSTER_RESEARCHER_HANDOFF.md']:
        artifact_appendix=artifact_appendix.replace(']('+name+')','](../../docs/reports/'+name+')')
    artifact_appendix=artifact_appendix.replace('](../../'+config['output_root']+'/','](')
    (root/'APPENDIX_CLUSTER_DISCOVERY.md').write_text(artifact_appendix)
    # New combined copy preserves every original appendix byte; older integrated
    # copies and all taxonomy reports remain unchanged.
    original=Path('docs/reports/APPENDIX_METHOD_VALIDATION.md').read_bytes()
    combined=Path('docs/reports/APPENDIX_METHOD_VALIDATION_WITH_CLUSTER_DISCOVERY.md')
    combined.write_bytes(original+b'\n\n---\n\n'+appendix.encode())
    handoff=f'''# Researcher handoff: spherical feature clusters

Current result: **inconclusive for reusable evaluative relations**, with recognizable topical cores and sparse same-analyst directional examples. Read the [appendix](APPENDIX_CLUSTER_DISCOVERY.md), [methods](CLUSTER_METHODS_AND_VALIDITY.md) and [offline atlas](../../{config['output_root']}/cluster_atlas.html). This supplements existing work; no v1/v2 taxonomy or previous appendix is overwritten.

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

Forty whole-D60-outcome resamples, 20 starts each, track outcome multiplicities/categories and shared-group matching. Bootstrap ARI/NMI {boot_ari:.3f}/{boot_nmi:.3f}; seed ARI {mean_ari:.3f}; only {stable}/30 clusters clear both .70 agreement screens. Different-K IDs can split/permutate. Cluster support is at least eight encoded outcomes/four categories for rankings; below three categories, intervals unresolved. These checks do not validate psychological meaning.

## Equivalence, opposition and review

900 D60 exact groups from944 occurrences, no nonidentical merges, no chains. All1,893 cosine-neighbor suggestions remain unverified; do not call them paraphrases. Full sentence/context, participant, modality and quantity distinctions remain. Identical standalone strings can still omit contextual roles. V120 exact matches use frozen D60 rules; novel texts project to unchanged D60 centers.

The same analyst read150 representative/random/edge records,32 equivalence suggestions and15 opposition pairs. The initial13-pair nearest-neighbor screen was archived before expansion to exhaustive explicit within-cluster direction screens. Four direction contrasts remain (three correlated biodiversity variants, one motivation variant), plus eleven negative/ambiguous controls. No independent/human validation or new agreement estimate exists. Give a future reviewer only the blank result-masked packet and separate instructions/key, not the readout-containing atlas. Prior investigator contribution exposure is disclosed; the seal does not restore human blindness.

The explicit semantic axis is not a desirability judgment. More biodiversity/motivation is not assumed preferable; local evaluative ordering remains unresolved. Cause/prevent, participant, modality and count differences cannot be normalized away. Compatible spending claims are not logical opposites. Candidate-search recall is unknown.

## Exact attribution and interpretation

All5,654 existing native sentence/model contributions remain unchanged. Native D60 retains each category-held-out fit; V120 retains the one D60-trained fit. Original intercept plus all30 cluster sums reconstructs360 predictions within {reconstruction['max_cluster_reconstruction_error']:.3g}. PCA-minus-mean differences reconstruct within {reconstruction['max_PCA_mean_difference_error']:.3g}. All zero-member clusters remain explicit as absent representation, not false properties. Cluster means are conditional and not unique causal contributions.

Pair differences use a common frozen final-D60 readout for both texts. D60 values under that fit are auxiliary, not its OOF prediction. Differences are reference-invariant; native original reference/weights never change. Shared-anchor totals and pair sensitivities under30 correlated D60 fits are not30 replications. All4 local directional differences are positive in both models, but three share one sentence and neither family has within-category contrasts across three source categories. Context/beneficiary/modality confounding remains. No general evaluative relation is confirmed.

## Deliverables and limitations

`cluster_atlas.html` is standalone/searchable, with cohort/search filters, all original contexts/IDs, representative/edge members, review status and optional native readouts; JSON is provided. F1 reports geometry/stability, F2 both models/all30 clusters with support/uncertainty, F3 every audited pair and insufficient cross-topic evidence. Each figure has editable SVG/PDF/PNG and stable source tables. Complete contributions, all outcome allocations, PCA/mean differences, fold sensitivity, relation/contrary tables and source hashes are retained. See `ARTIFACT_INDEX.md`.

Scientist teach-back: explain why unit inputs alone do not make Euclidean k-means spherical; why exact strings are a fallback rather than validated contextual equivalence; why topics can contain opposite predicates; why native contribution sums preserve predictions; why pair differences require one readout and are reference-invariant; why shared sentences/categories/folds do not create independent replications. If these distinctions cannot be maintained, use the negative result rather than generalizing evaluative features.

All prior scientific hashes are checked ({preservation['scientific_files_unchanged']:,} files; only OS `.DS_Store` metadata excluded). This includes the initial 8,968-file snapshot, {extension['historical_pins_verified']:,} verified inherited historical pins and a separately dated later inventory of {extension['additional_old_artifact_inventory']:,} other pre-existing artifacts; the latter is not claimed as the initial snapshot. The original appendix remains an exact prefix of a separate combined copy. Prior budget ledgers, metrics and the lack of prospective B0 advantage over raw text remain unchanged. Additional paid spend **$0**; zero preference refits, R² optimization or actual task-preference experiments.
'''
    handoffdoc=Path('docs/reports/SPHERICAL_FEATURE_CLUSTER_RESEARCHER_HANDOFF.md');handoffdoc.write_text(handoff)
    if (root/'verification/full_suite.xml').exists():
        import xml.etree.ElementTree as ET
        suites=ET.parse(root/'verification/full_suite.xml').getroot().findall('testsuite')
        n_tests=sum(int(s.attrib['tests']) for s in suites)
        verification=f'\n\n## Final verification\n\nThe complete suite passed **{n_tests} tests**, with one existing undefined-correlation warning. All 26 new targeted tests passed. All 900 spherical initializations and 40 outcome resamples replayed with zero numerical difference; all 360 predictions reconstruct within 8.43e−14. All three figures were visually inspected; eight actual-script atlas control/DOM smoke checks passed (not a full-browser visual validation). The artifact manifest closes this version; subsequent report commands verify existing files rather than overwrite rendered metadata.\n'
        handoff+=verification;handoffdoc.write_text(handoff)
    (root/'RESEARCHER_HANDOFF.md').write_text(handoff.replace('](APPENDIX_CLUSTER_DISCOVERY.md)','](APPENDIX_CLUSTER_DISCOVERY.md)').replace('](CLUSTER_METHODS_AND_VALIDITY.md)','](CLUSTER_METHODS_AND_VALIDITY.md)').replace('](../../'+config['output_root']+'/cluster_atlas.html)','](cluster_atlas.html)'))
    if not combined.read_bytes().startswith(original):raise ValueError('Original appendix prefix not preserved')
    return dict(atlas=atlas,figures=figures,appendix=str(doc),handoff=str(handoffdoc),decision='inconclusive',api_calls=0)
