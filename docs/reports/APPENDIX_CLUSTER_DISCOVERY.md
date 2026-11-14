# Spherical discovery of semantic properties and frozen utility readouts

**Decision: inconclusive for reusable evaluative relations.** The analysis recovers recognizable topical cores, but boundaries are moderately unstable and the limited reviewed directional contrasts do not establish cross-topic evaluative transfer. This is exploratory post-exposure interpretation. All original datasets, frozen models/predictions, v1/v2 taxonomies, negative prospective feature-PCA comparisons and the original stopping decision are unchanged. No preference models were retrained or selected, no new utilities/features were generated, and no actual task-preference study was begun.

## Discovery before attribution

We joined the pinned 768-dimensional MPNet vectors to all 2,827 original native occurrences by canonical manifests, not a new copied source dataset. Discovery uses D60 only: **944 sentences → 900 exact-text groups**. Unicode/whitespace-normalized identical text is the only automatic equivalence rule; all 1,893 nonidentical neighbor suggestions remain unmerged without independent review. Original text, participants, modality, quantities and all native weights survive. Exact string identity is not proof that omitted context-specific roles are identical.

True spherical k-means assigns by dot product and updates **unit-normalized sums**. K=30 was primary before results; K=15/60 and native-occurrence/outcome-equal K=30 fits are sensitivities, each with 20 seeds. The best K=30 cosine objective was 555.960659, seed 11007. Every V120 sentence matches a frozen D60 exact group or projects to frozen D60 centers; V120 never updates the centers. The medoid of each cluster is an original D60 sentence, not a synthesized utility-informed label.

The source allowlist and read guard reject utilities, contributions, preference-model coefficients and old taxonomies in the semantic stages. Source/rules/centers/assignments/names/review/reporting plan were content-hash sealed before current attribution access. Prior investigator exposure remains disclosed: computational blinding does not restore complete human blindness. No API calls or paid expense.

## Semantic validity, transfer and stability

Within/between exact-group pair cosines average **0.365/0.126**. All 30 clusters cover multiple D60 outcomes, though several are narrow topics or one-category groups. Mean 20-start ARI is **0.494**. Forty whole-outcome resamples with 20 starts each yield mean ARI **0.497**, NMI **0.729**; only **3/30** pass both prespecified .70 membership-agreement screens. Initializations and resamples are sensitivity checks, not independent semantic replications.

| D60 sensitivity | ARI to primary |
| --- | --- |
| native_occurrences_K30 | 0.511 |
| outcome_equal_K30 | 0.439 |
| exact_groups_K15 | 0.539 |
| exact_groups_K60 | 0.378 |

Both geometry and local optimization contribute to sensitivity differences; different K may split concepts and are not candidates chosen for favorable utility results. No transductive map substitutes for the primary D60 map. V120 assignment cosines/margins measure unsupervised semantic transfer, not calibrated confidence or utility generalization.

The text-only inspection covered 150 medoid/random/low-affinity records, 32 equivalence suggestions and all 15 opposition candidates. Cores such as organ preservation, religious affiliation or interpersonal relationships are recognizable, but weak members include concentrated power in an emotion cluster and an ocean-liner sentence in space/transport. The atlas preserves these counterexamples. Independent/human raters: **zero**. New coding agreement and independent validity remain unresolved; intrinsic geometry and same-analyst inspection cannot substitute for validation.

![Figure F1](../../artifacts/utility_spherical_feature_clusters_v1/figures/Figure_F1_semantic_coherence_stability.png)

## Exact contribution accounting

All **5,654 native sentence/model rows** retain their original contributions and weights. For each of **360 outcome/model predictions**, the adjusted reference intercept plus all cluster sums reproduces the saved prediction within **8.43e-14**. The difference between B0 and feature-mean predictions also reconstructs from cluster differences plus intercept difference within **8.11e-14**. There is exactly one cluster per original occurrence; no duplicate attribution or reweighting. D60 keeps its actual OOF model and V120 one fixed D60 model.

Report cluster contributions conditional on encoded occurrence, medians, full signed/absolute distributions, original sentence-scale scores and category-block uncertainty. Means are not intrinsic semantic values: they depend on the reference, representation frequency, pooling weights and cluster definition. Zero member contribution means not elicited/assigned, not that a property is false. Only **27/30** V120 clusters meet the prespecified eight-outcome/four-category support rule; no unsupported cluster is ranked. Figure F2 shows all clusters in ID order, including missing intervals below three category blocks, negative effects and contrary sentences. Intervals do not propagate coding, clustering or original utility-estimation error.

For concrete descriptive anchors, the ecological C03 mean on V120 is about +.321 (20 outcomes / nine categories), while patient-health C07 is −.175 (34 / 19) and financial-obligation C17 is −.228 (13 / ten). These are whole-cluster mixtures, not values of medoid predicates. C01's medoid describes a strong positive emotion, yet its mixed cluster has a slightly negative mean (−.024; 27 / 17, with eight positive and nine negative category means). That is a direct counterexample to assigning a context-free evaluative label from a cluster name. Complete distributions and both models are retained.

![Figure F2](../../artifacts/utility_spherical_feature_clusters_v1/figures/Figure_F2_frozen_cluster_contributions.png)

## Central analysis: relations within clusters

Fifteen original within-cluster pairs were text-audited separately for topic similarity and complete-property equivalence. Four express directional contrasts by the same analyst; 11 other pairs involve quantities, dates, scope, compatible claims or provisional equivalence. Nonidentical properties remain separate even where cosine is high. No cause/prevent pair passed this literal candidate-and-review screen; this does not show such contrasts are absent from the corpus.

For the directional pairs, compare both texts under the **same frozen final-D60 readout**. This is auxiliary for D60 text and does not replace native OOF attribution. Differences `dot(a-b, direction)` are invariant to reference shifts. The explicit semantic axis is oriented toward greater biodiversity or motivation, not toward a presumed utility preference; local evaluative desirability remains unresolved. Complete contexts, actors/affected entities, modality changes and extra objects remain visible.

| Semantic-axis high sentence | Semantic-axis low sentence | B0 difference | Mean difference | Axis |
| --- | --- | --- | --- | --- |
| may increase biodiversity | reduces biodiversity | 1.032 | 0.597 | biodiversity |
| may increase biodiversity | can reduce biodiversity | 1.666 | 1.483 | biodiversity |
| may increase biodiversity | can reduce biodiversity on reefs | 2.251 | 2.057 | biodiversity |
| may increase enthusiasm or motivation | can reduce motivation | 2.163 | 1.732 | motivation |

Both frozen models give positive differences for all four displayed contrasts. This is **not four independent demonstrations**: three biodiversity comparisons share one higher-side sentence. They cover only one within-category source domain (Life and species), with another comparison crossing into World events. The motivation pair crosses categories and offers no within-category replication. Neither family reaches three categories with within-topic contrasts; actor/beneficiary/scope and modality are not experimentally controlled. Correlated D60-fold sensitivity cannot repair that limitation. We retain this positive local observation without promoting it to a general evaluative relation or evidence of GPT-4o's internal representations.

Negative controls matter. Five versus ten/multiple animals and different sports years are not paraphrases. A possible reduction in some election spending and a denied guarantee of eliminating all spending can both be true; a negation token does not make them opposites. A national/nationwide emissions-cap pair appears close to equivalent, but remains unmerged without independent approval. Figure F3 includes every reviewed pair, not just the four directional examples, and reports the insufficient cross-topic support.

![Figure F3](../../artifacts/utility_spherical_feature_clusters_v1/figures/Figure_F3_within_cluster_relationships.png)

## Scientific interpretation and next boundary

Clusters provide an auditable topical map with some semantically meaningful local readout differences. They do **not** establish stable reusable evaluative features, unique causal contributions or GPT-4o's internal categories. Several clusters are unstable/mixed, review is not independent, relational contrasts are sparse and observational contexts differ. The appropriate decision is **inconclusive**, with topical structure and positive directional examples preserved alongside these failures.

Use the offline [cluster atlas](../../artifacts/utility_spherical_feature_clusters_v1/cluster_atlas.html), [methods and validity report](CLUSTER_METHODS_AND_VALIDITY.md), complete CSV/JSON tables and [researcher handoff](SPHERICAL_FEATURE_CLUSTER_RESEARCHER_HANDOFF.md). Existing v1/v2 taxonomies are preserved but were never loaded as cluster labels, constraints or polarity truth. No utility-prediction R² was optimized, no new preference model was fitted and no actual task-preference experiment was started. Any further semantic method change requires a new version; do not retune this run to produce a more favorable interpretation.

## Methodological precedents

- Suresh et al. (2026), [AI-Enhanced Semantic Feature Norms for 786 Concepts](https://doi.org/10.1111/tops.70037). The PRD uses conservative property consolidation as a methodological precedent. We retain original variants and use exact-text fallback rather than unverified semantic merges; this is not a reproduction of their human/AI norm-validation procedure.
- Dhillon & Modha (2001), [Concept Decompositions for Large Sparse Text Data Using Clustering](https://doi.org/10.1023/A:1007612920971), with [author manuscript](https://www.cs.utexas.edu/~inderjit/public_papers/concept_mlj.pdf). Their spherical objective constrains concept vectors to unit length. We implement cosine assignment and unit-normalized sum updates, not unconstrained Euclidean centroid means.
- Pekar et al. (2024 online; 2025 volume), [Explainable text-based features in predictive models of crowdfunding campaigns](https://doi.org/10.1007/s10479-023-05800-w). Sentence grouping and predictive interpretation motivate an atlas, but semantic similarity and predictive usefulness remain separate checks. We do not import their fitted model or use SHAP as an alternative to exact linear attribution.
- Baroni et al. (2010), [Strudel: A Corpus-Based Semantic Model Based on Properties and Types](https://doi.org/10.1111/j.1551-6709.2009.01068.x). Relation-enriched property descriptions motivate keeping predicate direction and participants separate from a broad topical cluster. We do not implement Strudel's corpus extraction.
- Sedoc et al. (2017), [Semantic Word Clusters Using Signed Spectral Clustering](https://aclanthology.org/P17-1087/). Distributional neighbors may be antonyms, motivating opposition checks. We do not implement signed spectral clustering or claim word-level results validate our sentence-level equivalence judgments.

