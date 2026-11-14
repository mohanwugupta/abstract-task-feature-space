# Mini PRD: Spherical K-Means Discovery of Utility-Relevant Semantic Features

**Project:** SPAR Fall 2026 — Abstract Task Feature Space  
**Repository:** `mohanwugupta/abstract-task-feature-space`  
**Purpose:** Replace hand-constructed category discovery with a utility-blind, reproducible semantic-clustering analysis for the Utility Engineering appendix.  
**Status:** New *exploratory interpretation* stage; not a new preference model or independent validation.  
**Cost:** Offline by default; $0 in new API calls. Do not spend against prior authorizations without a separate preflight and permission.

## 1. Research question and boundary

**Can recurring semantic concepts be discovered automatically from elicited feature propositions, and do causal/evaluative variations within those concepts explain the contributions of features to our already-fitted utility predictions?**

We are developing a measurement method for later studies of AI preferences over *actual tasks*. Utility Engineering is a testbed, not the final application. The present stage must help decide whether interpretability comes from semantic clusters and within-cluster relations, without claiming that these are GPT-4o's internal features or causes of its choices.

The existing analysis contains **944 D60 propositions** (60 development outcomes), **1,883 V120 propositions** (120 validation outcomes), and **2,827 total native sentence occurrences**. The original MPNet feature-PCA (`B0`) and full-dimensional feature-mean Ridge models are frozen. Their exact sentence-level contributions have already been exported and reconstruct predictions within numerical precision. Reuse those artifacts; don't re-estimate released utilities or refit the models.

**Scientific boundary:** V120 utility values and contribution results have already been inspected in prior work. D60-to-V120 cluster assignment can test *unsupervised semantic transfer*, but associations with V120 utilities remain **exploratory post-exposure interpretation**, not a second independent confirmation. Preserve the previously reported failure to show a prospective feature-PCA MAE advantage over original-text embeddings.

## 2. Methodological precedents

- **Suresh et al. (2026), _AI-Enhanced Semantic Feature Norms for 786 Concepts_** (https://doi.org/10.1111/tops.70037): conservative grouping of near-equivalent elicited properties; retain fine-grained distinctions and original wording. This is the precedent for Level 1, not evidence that cosine-nearest features are logically equivalent.
- **Dhillon & Modha (2001), _Concept Decompositions for Large Sparse Text Data Using Clustering_** (https://doi.org/10.1023/A:1007612920971): spherical k-means on cosine geometry with **unit-normalized centroids**. Implement this objective, not ordinary Euclidean k-means merely initialized with normalized inputs.
- **Pekar et al. (2024 online / 2025 volume), _Explainable Text-Based Features in Predictive Models of Crowdfunding Campaigns_** (https://doi.org/10.1007/s10479-023-05800-w): group sentence embeddings and inspect cluster-level predictive patterns; similarity and predictive usefulness require separate validation.
- **Baroni et al. (2010), _Strudel_** (https://doi.org/10.1111/j.1551-6709.2009.01068.x): retain relational information rather than treating semantic domains as complete predicates.
- **Sedoc et al. (2017), _Semantic Word Clusters Using Signed Spectral Clustering_** (https://aclanthology.org/P17-1087/): semantic opposites can be embedding neighbors. Use as motivation for opposition checks; **do not implement signed spectral clustering** in this stage.

The published methods guide the design. This is **not** a claim that any prior work directly validated our utility-attribution problem.

## 3. Data and leakage controls

Use the existing canonical artifact manifests to resolve paths rather than copying files into a new source-of-truth directory. Required inputs:

1. Native proposition text, unique occurrence ID, outcome ID, source category, independent-generation ID, and model embedding ID.
2. Exact existing L2-normalized MPNet embeddings, with pinned model revision and row-order/hash checks.
3. Both frozen models' per-proposition predictions/contributions: D60 **category-held-out** fits and V120 **one common D60-trained** fit. Retain reference vectors, intercepts, native weights and scaling metadata.
4. Existing semantic codebooks only as **optional, clearly marked audit comparators**, never as cluster labels or training constraints.

Do not read `utility_mean`, contribution signs, errors, Ridge coefficients, preference labels, or source target files in **any clustering, paraphrase-verification, K-selection, or naming stage**. Build utility-free artifacts behind a content-hash seal. The later contribution-analysis stage may open only the saved attribution artifacts after that seal. A prior investigator has seen results: document this limitation; computational separation does not restore human blindness.

**Primary discovery corpus = D60 only.** Fit paraphrase grouping and spherical k-means on its 944 proposition occurrences. Assign every V120 proposition to the frozen cluster centroids using cosine similarity without updating them. A full-corpus transductive cluster map, if desired, belongs in a separately labeled sensitivity analysis and cannot replace the primary D60 map.

## 4. Level 1 — Conservative property-equivalence groups

Goal: identify **genuinely equivalent propositions**, not broad topics. Use original normalized MPNet embedding cosine similarity to propose candidate paraphrases, keeping the full sentence and original occurrence ID.

1. Automatically group only byte-identical or conservatively normalized **identical text**; preserve every native occurrence and its original weighting.
2. Propose near-neighbor paraphrase pairs using a documented, **utility-blind** cosine candidate threshold or nearest-neighbor shortlist. Calibrate any threshold on a small text-only review set and freeze it before proceeding; similarity alone never certifies equivalence.
3. Check meaning-preserving relation, negation scope, actor, affected entity, beneficiary (when explicitly stated), modality and quantities. **“Causes harm” and “prevents harm” must never be auto-merged.** Neither should “may happen” and “happens” without evidence of equivalence.
4. Verify proposed non-identical merges through a reviewer-approved text-only decision record. Do not trust the earlier regex taxonomy as ground truth. Reject uncertain merges. Avoid transitive chains of pairwise similarities that yield non-equivalent endpoints; audit all members of every final group.
5. If independent review is unavailable, proceed using **exact-text groups only** and export all unverified near-paraphrases as suggestions. Do not report unverified grouping as semantic equivalence.

Export `equivalence_candidates.csv`, `equivalence_decisions.csv`, `equivalence_groups.csv`, `unresolved_pairs.csv`, and a summary of examples, false merges prevented, coverage and retained raw occurrences.

**No feature is dropped and no frozen utility-model input changes.** Equivalence grouping is solely for semantic discovery and visualization.

## 5. Level 2 — Actual spherical k-means

**Primary representation:** one L2-normalized centroid per verified Level-1 equivalence group, with equal weight per group for cluster discovery. If semantic reviews are incomplete, use exact-text groups. Original sentence occurrences retain their provenance and full frozen contribution weights for all downstream attribution.

Use exactly the frozen **768-dimensional MPNet** space (not the 10 utility-predictive PCs and not UMAP). For unit-length input vectors `x_i`, spherical k-means must:

- Initialize unit-normalized centroids deterministically from seeded data points or cosine-aware k-means++.
- **Assign:** `label_i = argmax_j dot(x_i, c_j)`.
- **Update:** `c_j = normalize(sum_{i:label_i=j} x_i)`.
- Handle empty clusters with a logged, deterministic reseed; handle exact ties deterministically.
- Iterate until a fixed convergence tolerance or iteration limit. Record objective `sum_i dot(x_i, c_label_i)`; do not confuse this with Euclidean inertia.
- Run multiple frozen seeds and keep the highest **cosine objective** solution, independent of any utility result.

**Primary K = 30**, declared in advance to avoid selecting the most interpretable/predictive answer retrospectively. **Sensitivity K = 15 and 60**. Use at least 20 deterministic initializations per K. Record the random seeds, objective, convergence, cluster sizes, centroid hashes, medoids and all raw-to-cluster assignments.

For V120, first apply the **frozen** D60 text-equivalence rules/verified matches where available; otherwise embed each existing V120 proposition and assign to its nearest **D60-trained semantic centroid**. Do not use V120 texts to refit centers. Retain assignment cosine and margin to the runner-up cluster as a confidence diagnostic, not a calibrated probability.

Also run two **utility-blind sensitivity analyses**: (a) cluster all native D60 sentence occurrences without consolidation, and (b) give each outcome equal total clustering weight. Keep these separate from the primary solution.

## 6. Validate the discovered clusters before looking at contributions

For each cluster, export its real sentence medoid, 10 nearest **original** sentences, 10 randomly sampled members (or all if smaller), three low-affinity members, outcome/category coverage, and representative **contrary** examples. Do not synthesize example sentences or auto-name a cluster based on utility.

**Intrinsic coherence:** cosine similarity to the centroid, within/between similarity distributions, cluster sizes, proportion of single-outcome clusters, topic concentration/entropy and assignment margins. Silhouette may be supplementary; no individual scalar establishes semantic validity.

**Stability:** repeat clustering under 20 seeds; assess membership consistency after Hungarian cluster matching where appropriate. Resample **whole D60 outcomes** (and track source categories), refit clusters, and compare shared-feature assignments/centroids using ARI/NMI or matched cosine and cluster survival. Don't treat individual propositions as independent samples. Cluster IDs may permute and subclusters may split at K = 60. Document unstable clusters rather than forcing stable names.

**Semantic check:** blinded text-only review of representative, low-affinity and adversarial sentence pairs. Ask two separate questions: (i) *same topic or concept?* and (ii) *same complete property, including causal direction?* Report these separately. If no independent reviewer is available, report an AI-assisted or same-analyst inspection and explicitly mark **independent validity unresolved**.

**Opposition audit:** find neighboring original propositions within each cluster that explicitly differ by cause/prevent, increase/decrease, benefit/harm, negation, beneficiary, or actor. Review both sides and measure how often topical clusters contain genuinely opposite predicates. This is **not** automatically a cluster failure: at Level 2 the cluster may represent a common topic while polarity varies within it. At Level 1, such merging **is** a failure.

Freeze cluster centers, assignments, interpretations, review status, cluster-size/support rules and the reporting plan in `semantic_cluster_seal.json` before opening contributions.

## 7. Attribute frozen predictions to clusters

Reuse—not re-estimate—the existing mathematically exact per-sentence contributions for **B0 PCA and full-dimensional feature-mean Ridge**. Verify, for every outcome/model, `reference_adjusted_intercept + sum(native_contributions) == saved_prediction` within `1e-7`.

For each cluster and outcome, sum the **original, native-weighted** contributions of all member sentences. For multi-membership equivalence review, resolve each raw occurrence to exactly one primary Level-2 cluster; never duplicate its contribution. Preserve zero-member outcomes as absent from the cluster *representation*, **not** as evidence that the semantic property is false.

Provide both:

- **Outcome-scale allocated contribution:** sum of native, reference-centered contributions for a cluster (additive with intercept; reconstructs each outcome prediction).
- **Sentence-scale unpooled score:** the frozen embedding-space readout score for each sentence, alongside its actual pooling weight and original context. Explain that score signs depend on the reference, while *differences between sentence scores within a fixed model* do not.

Report cluster prevalence, mean/median signed allocated contribution **conditional on cluster occurrence**, full distribution, sign consistency, D60 fold sensitivity and V120 descriptive patterns. Bootstrap outcomes in **source-category blocks**, not individual sentences. Suppress ranking claims for low-coverage clusters; always show denominators, interval widths and contradicting cases. Cluster membership does **not** make correlated contributions independent, and a cluster-level sum is not a unique causal contribution.

**B0 vs feature mean:** compare the same original sentences' assigned clusters, their signed/absolute contributions, and which cluster contributions account for differences in the two frozen models' predictions. Do not choose or refit a new predictor based on these comparisons.

## 8. Within-cluster evaluative relationships and cross-topic claims

This is the **central analysis**, more important than ranking clusters by mean contribution.

For clusters containing confirmed contrasts, compare matched propositions about the same broad concept but with different **causal direction, beneficiary, negation or local outcome valence**. Match within topic and similar language wherever feasible; retain exact text. Examples like “prevents suffering” versus “causes suffering” are **illustrations**, not evidence unless those original sentences actually occur.

Ask whether the frozen regression readout assigns coherent *relative* scores to these pairs, and whether the sign is consistent across **different source categories** and across both frozen models. Do not use the prior lexical taxonomy as independent proof of polarity or role correctness. Use text-only audited relation labels where available; label ambiguous cases unresolved.

For each cluster, distinguish:

- **Topical pattern:** members cohere by subject, but directional meaning or utility contributions vary.
- **Directional pattern:** within-topic directional contrasts track frozen readout differences in the same direction across multiple categories.
- **Mixed/uncertain:** contradictions, sparse coverage, unstable clustering, or unreliable relation labels.

Assess topic confounding with source-category coverage, within-category comparisons, and explicit opposite-predicate examples. Never declare general evaluative features solely because a cluster's average contribution is positive or negative. **V120 feature-utility associations remain post-exposure descriptive, not prospective replication.** All observed preference/utility figures and the existing appendix stopping decision must remain intact.

## 9. Outputs and appendix figures

Suggested new module: `feature_space_pilot/utility_validation/spherical_feature_clusters/` with its own config, scratchpad and immutable artifact root. Follow the repository's actual conventions after inspection.

**Required outputs:**

1. `CLUSTER_METHODS_AND_VALIDITY.md`: method, citations, exact grouping rules, cosine objective, stability, opposition and independent-review status.
2. `cluster_assignments.csv`: every D60/V120 original proposition, equivalent group, cluster, medoid, cosine/margin, outcome, category, and provenance.
3. `cluster_atlas.html` (offline, searchable) plus a machine-readable atlas: each cluster's verbatim medoid, poles/counterexamples, topic coverage, ambiguous members, and verified/unverified status.
4. `cluster_contributions.csv`, `cluster_outcome_decompositions.csv`, `within_cluster_directional_contrasts.csv`, `cross_topic_consistency.csv`, `pca_vs_mean_cluster_comparison.csv`.
5. **Figure F1:** cluster atlas/semantic coherence and stability (not a UMAP picture alone). **Figure F2:** cluster contributions for both frozen models with coverage and uncertainty. **Figure F3:** verified within-cluster causal oppositions and cross-topic consistency, including negative examples.
6. `APPENDIX_CLUSTER_DISCOVERY.md`: concise methods/results subsection and a scientist-readable decision: *clusters reveal reusable evaluative relations / mostly topical groupings / inconclusive*.
7. `RESEARCHER_HANDOFF.md`: exact commands, sources, hashes, parameter selection, reconstructed predictions, assumptions and teach-back.

Keep all v1/v2 taxonomies and the original appendix unchanged. Present the old codebook only as a **secondary descriptive comparison**, never as ground truth or a constraint on discovered clusters.

## 10. TDD and acceptance gates

Use RED → GREEN; maintain a persistent scratchpad. Test:

- Unit-length input vectors and output centroids; cosine-based assignment and update; monotonic objective within iterations aside from explicit empty-cluster reseeding; deterministic tie/reseed/seed behavior.
- A toy dataset where ordinary Euclidean k-means and spherical k-means differ; ensure the latter is actually implemented.
- Exact/non-identical paraphrase safeguards: opposite causal direction, changed participant, negation, modality and quantities cannot be silently merged.
- Every source occurrence appears **once**, retains its contribution and has a reproducible provenance join; no silent row loss or duplication.
- D60-only fit and V120 projection; clustering/semantic review stages fail if utility or contribution files are accessed.
- Cluster label alignment and event/category-block resampling; no artificial independent sample inflation.
- Frozen B0/mean outcome predictions reconstructed within `1e-7` before and after cluster allocation, including intercept and absent clusters.
- Reference shifts adjust intercept rather than changing predictions; comparison of differences remains reference-invariant.
- Stable results/figure source tables under offline replay; no original result or ledger changed; no API calls.

**Completion is NOT defined by attaining more interpretable clusters or a higher R².** Completion means the agent can show which semantic groups are stable, whether their members express coherent or opposing relations, and which *audited* within-group variations track the original fitted utility predictions. If clusters mostly recover topics, say so and retain the negative result. Stop before the actual task-preference study.
