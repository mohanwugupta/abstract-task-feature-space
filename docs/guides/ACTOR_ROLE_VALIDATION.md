# Reproducing actor-role and grammatical-voice validation

[Research findings and recommendation](../reports/ACTOR_ROLE_VALIDATION_REPORT.md) · [Mini PRD](../specs/actor_role_validation_prd.md) · [Implementation record](../notes/scratchpad_actor_role_validation.md)

## Commands

Run from the repository root:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m feature_space_pilot.utility_validation.actor_role --stage all
```

Individual stages are `audit`, `embed`, `analyze`, `report`, `verify`. Audit seals the prior five-case review, 80 controlled sentences, labels, partitions, regularization grid, null/uncertainty procedures, decision logic, code and original-source hashes before inference. Editing any of these invalidates the seal and requires a separately documented run.

The embed stage dispatches to the existing pinned local inference environment at `artifacts/utility_embedding_pca/python_deps/inference_env/bin/python`. It reuses the exact original MPNet/MiniLM weights, tokenizer, pooling and normalization, refuses missing weights, and never downloads or substitutes models. It embeds only each sentence, without metadata or prefixes. All other stages use the project `.venv`. No API credentials or paid requests are used.

## Fresh replay and tests

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.actor_role --stage all --recompute
.venv/bin/python -m pytest tests/utility_validation/test_actor_role.py -q
.venv/bin/python -m pytest tests/utility_validation -q
.venv/bin/python -m pytest -q
```

Recompute freshly embeds all 160 model/sentence vectors, repeats all reader fits and 99 event-block negative controls across all frozen source-PCA views, and regenerates numerical exports and plots. Existing outputs are immutable; the same-device replay is checked for identical bytes. Actual linear fits and cached operators must agree within `1e-8`. Full weight, tokenizer, package, row-order and vector hashes are recorded. No sentence is truncated.

## Method

Twenty base events × two actors × two voices produce 80 sentences across five topics. Every event keeps the action, object and third-party recipient fixed. Both actor names appear once and matched actor variants have identical word multisets. Two contrast/negation families vary mention order and are distributed across topics and actions. AI review is explicit; no independent human validation is claimed.

The original opposite-voice prototype is continued as an explicit opposite-training-voice unit-contrast reader. A balanced prototype uses all voices allowed by the partition. Both are paired candidate discrimination methods. The linear probe is an unpaired train-standardized L2 least-squares binary classifier (RidgeClassifier equivalent), using assistant+1/user−1 labels. It is a semantic probe, not new utility fitting. Alpha in `{0.1,1,10,100}` is chosen by inner leave-training-topic-out balanced accuracy; ties favor larger alpha. No test labels select preprocessing or regularization.

Ten evaluation protocols separate:

- Held-out-topic both-voice and bidirectional cross-voice transfer.
- Held-out-event both-voice and bidirectional cross-voice transfer.
- Same-event active→passive and passive→active familiarity controls.
- Held-out-template transfer with topics allowed to recur.
- Joint held-out-topic-plus-template transfer.

All four variants stay grouped for event-held-out testing and uncertainty. Same-event controls explicitly permit event overlap across voices. Do not claim topic/template joint generalization from the two separate tests.

Full embeddings and all 30 original category-held-out predictive PCA bases are evaluated. Each basis uses its old selected K and is never refitted on actor data. Source-PCA views are averaged within each sentence before event bootstrap; they do not multiply the number of events. Global descriptive PCA is not used.

Ninety-nine event-block label permutations flip all four related labels together and repeat inner alpha selection and supervised fitting. Global label inversions are equivalent for these signed readers and are deduplicated. Conditional event-bootstrap ranges, p-values, source-view variation, confusion matrices and individual failures are retained. With only 20 authored events, these are bounded methodological diagnostics, not population guarantees.

## Files

| Location | Contents |
|---|---|
| `configs/actor_role_validation.json` | Frozen reader definitions, protocols, alpha grid, nulls, seed and progression rules |
| `data/utility_validation/actor_role_prior_audit.json` | Audit of five previous cases, before new stimulus construction |
| `data/utility_validation/actor_role_pairs.csv` | 80 reviewed actor/voice sentences and stable base-event metadata |
| `feature_space_pilot/utility_validation/actor_role/` | Isolated seal, local inference, grouped readers, analysis, report and CLI |
| `artifacts/utility_actor_role/actor_role_v1/` | Separate immutable study root |
| `preflight_seal.json`, `review_seal.json` | Data/label/code/source boundary and reviewed quartet table |
| `embeddings/{mpnet,minilm}/` | Exact local vectors and model/package provenance |
| `analysis/summary.json` | Reader metrics, frozen decision, source K, partitions and null assignments |
| `analysis/sentence_predictions.csv` | All 104,160 reader/sentence/source-view predictions |
| `analysis/permutation_metrics.csv` | All 186,000 actual/null reader metrics |
| `analysis/voice_invariance.csv` | 1,240 event/model/source-view geometric comparisons |
| `analysis/fits/` | Actual actor classifier parameters, scalers, inner partitions and null alphas |
| `reports/` | Full synthesis, scope/reader tables, confusion matrices, failure analysis, handoff and four PNG/SVG/PDF figures |
| `verification.json` | Output hashes and preservation of 885 prior source/artifact fingerprints |

No Utility Engineering data, original results, budget ledgers or model caches are overwritten. No embedding/PCA optimization, representation repair or task-preference pilot is included.
