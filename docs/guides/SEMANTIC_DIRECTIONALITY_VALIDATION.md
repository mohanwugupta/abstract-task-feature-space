# Reproducing semantic directionality and role-preservation validation

This isolated study implements [the PRD](../specs/semantic_dir_role_pres.md). Start with [the research synthesis](../reports/SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md) and [implementation record](../notes/scratchpad_semantic_directionality_validation.md).

## Commands

From the repository root, using the existing project environment and pinned inference environment:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m feature_space_pilot.utility_validation.semantic_directionality --stage all
```

Individual stages are `audit`, `embed`, `analyze`, `report`, and `verify`. `audit` must succeed first: the exact sentences, semantic/paraphrase labels, AI reviews, source-bundle modifications, expected directions, decision logic, config, measurement code and original source hashes are sealed before inference. A stimulus revision invalidates the old seal; use a new, explicitly documented run instead of changing frozen inputs.

`embed` dispatches to `artifacts/utility_embedding_pca/python_deps/inference_env/bin/python`, reusing the exact local MPNet/MiniLM revisions, pooling and normalization from the prior experiment. It never downloads weights or substitutes models. Missing dependencies or weights are an error. See [the original embedding setup](FEATURE_EMBEDDING_PCA_VALIDATION.md) if the cache must be materialized on another machine.

The remaining stages use the project `.venv`. No API credentials are read, no paid calls are permitted, and no diagnostic preference model is trained. The original 60-outcome experiment's data and artifacts remain unchanged.

## Fresh deterministic replay and tests

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.semantic_directionality --stage all --recompute
.venv/bin/python -m pytest tests/utility_validation/test_semantic_directionality.py -q
.venv/bin/python -m pytest tests/utility_validation -q
.venv/bin/python -m pytest -q
```

Recompute freshly embeds all 138 input rows per model, repeats the full and all frozen-PCA diagnostic views, repeats every prototype/null calculation and all 540 frozen-model substitutions, and regenerates the figures/reports. It compares against immutable content rather than silently starting a new method. The pinned same-device run is checked for byte-identical outputs; reconstruction tolerance is `1e-8`, declared numeric replay tolerance `1e-7`, and independently re-encoded native sentences have a `1e-6` batching/padding comparison tolerance. The original cached native vectors remain the exact utility-sensitivity baselines.

## Method and interpretation

There are 40 triplets (120 unique sentences), five topics and four relation classes. Class C separates actor and beneficiary roles; neither has a utility direction. Classes B/D counterbalance helpful/harmful target activities so prevention/failure is not inherently beneficial or harmful. Nine source-bundle substitutions have complete original/modified lists and coherence notes; four ambiguous changes have no expected utility ordering.

A parameter-free prototype averages unit canonical difference vectors. Every test pair excludes its entire topic and complete template family from the prototype. Both contrast orders give balanced classes. All 32 topic-block sign permutations repeat the same reader. With five topics and global-sign symmetry, minimum exact p is at least `2/32`.

All 30 original predictive feature-PCA bases are verified through actual training outcome and sentence indices. At K2/5/10/20 and each original selected K, the study measures squared difference-energy retention and repeats cross-topic accessibility. The global descriptive PCA is not used. Thirty overlapping bases are correlated sensitivity views; they are averaged within each pair before topic resampling.

Each synthetic edit changes one native feature occurrence. Unchanged features are numerically identical. Original pooling and the old held-out-category model reproduce the original OOF prediction. Pooling changes the mean by exactly `delta/n`, and frozen standardized Ridge weights decompose the score change. Other fitted contexts are exploratory and may have trained on that source outcome. No new GPT-4o utility or preference observations result from these synthetic scores.

The predeclared decision uses the primary MPNet model; MiniLM is separately reported. The report distinguishes a failed accessibility reader from proof of absent information, projection loss from magnitude reduction, and readout sensitivity from actual observed preference. The tracked synthesis adds explicit small-sample/degenerate-bootstrap cautions and identifies the actor active/passive limitation; it does not alter the frozen gate or optimize the stimuli after seeing results.

## Files

| Location | Contents |
|---|---|
| `configs/semantic_directionality_validation.json` | Frozen metrics, null, seed and progression rules |
| `data/utility_validation/semantic_directionality_pairs.csv` | 40 reviewed minimal pairs, paraphrases, stable IDs and semantic/evaluative labels |
| `data/utility_validation/semantic_directionality_substitutions.json` | Nine preselected edits, exact source row IDs, warrants/coherence notes and excluded contradictions |
| `feature_space_pilot/utility_validation/semantic_directionality/` | Input/seal, local inference, pure diagnostics, frozen-model analysis, reporting and staged CLI |
| `artifacts/utility_semantic_directionality/semantic_directionality_v1/` | Separate immutable run |
| `preflight_seal.json`, `stimulus_review_seal.json` | Data/code/source freeze and AI review boundary |
| `embeddings/{mpnet,minilm}/` | Real vectors and row-aligned model/package/weight provenance |
| `analysis/triplet_similarity.csv` | Cosines and paraphrase/reversal margins |
| `analysis/cross_topic_predictions.csv`, `topic_block_nulls.csv` | Every held-out prediction, prototype training ID and grouped null |
| `analysis/pca_difference_retention.csv` | All 12,000 pair/model/fold/K contrast-retention rows |
| `analysis/frozen_utility_sensitivity.csv` | All 540 edit/model/fold effects, PC contributions and own-category-held-out flags |
| `reports/` | Embedding, PCA and sensitivity reports; synthesis; topic tables; handoff; four PNG/SVG/PDF figures |
| `verification.json` | Original-source preservation and output hashes |

Original specifications and frozen run records are preserved. No actual task-preference pilot, representation repair or new feature-family coding system is included.
