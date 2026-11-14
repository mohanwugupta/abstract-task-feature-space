# Luna feature-derived OOD research handoff, v1

This is an export and exploratory inspection of the **existing, frozen** `source_augmented_baseline_mean` Luna predictor. It is not an OOD experiment. All 510 original outcomes and all 8,046 native C8×2 feature occurrences are included. No fitting, retuning, encoding, model/API calls or new outcomes were used to prepare this handoff. Git network publication is separate from model execution.

## Contents

| File | Contents |
|---|---|
| `outcomes.csv` | 510 verbatim originals, original integer and legacy IDs, categories, both Luna utility estimates and all six frozen predictions. |
| `features.csv` | All 8,046 original occurrences with stable row IDs, generation IDs, repetition, zero-based within-run position, category, exact source row/hash, inherited annotations and quality flags. |
| `feature_contributions.csv` | Every occurrence's unpooled signed score, actual `1/n` pooled contribution, original prediction, reference/intercept and observed-only signed-score sensitivity. |
| `reconstruction.csv` | Per-outcome sum and reference intercept versus saved primary prediction. |
| `contribution_reference.json` | Common 768D reference, effective embedding direction and exact accounting convention. |
| `frozen_models/` | Six byte-identical parameter JSONs, original inference contract and model seal, encoder source configuration, generation/corpus manifests and exported preprocessing metadata. No encoder binaries or raw journals. |
| `feature_vectors.npz` | Compressed original float32 unit vectors, original ownership, aligned row IDs, original-text vectors and source outcome IDs. About 22 MiB compressed, included directly as a manageable indexed data file. |
| `FEATURE_CANDIDATES.md`, `feature_candidates.csv` | Preliminary 30-candidate inspection, positive and negative contributors, recurrence, examples, sensitivity signs, caveats and potential relations. |
| `candidate_contexts.csv` | Every original context for each candidate, signed contribution, full outcome prediction and utility estimates. |
| `candidate_neighbors.csv` | Ten distinct-wording nearest neighbors for each candidate, raw cosine and literal role/direction/negation flags. Similarity is not equivalence. |
| `candidate_pairs.csv` | All 435 unordered candidate pairs; exact-phrase co-occurrence across all 510 originals, Jaccard, cosine and marginal counts. |
| `exact_proposition_inventory.csv` | All 7,295 distinct casefold/whitespace phrases, their occurrence IDs, scores, examples and recurrence; not just the selected extremes. |
| `lexical_probes.csv`, `lexical_probe_members.csv` | Six explicitly defined post hoc wording searches with complete matched occurrences; inspection probes, not semantic equivalence classes. |
| `SOURCE_MANIFEST.json`, `EXPORT_MANIFEST.json` | Exact input path/SHA256 ledger and checksums of the handoff. |
| `verify.py`, `export.py`, `candidates.py`, `test_export.py` | Portable integrity checker, reproducible local-source exporter, exploratory selection code and numerical accounting tests. |
| `RESEARCHER_HANDOFF.md` | Short conclusions, limitations and suggested review order. |

## Representation and scale

Generation used the frozen baseline C prompt, `gpt-6-luna`, low reasoning and two independent lists of up to eight propositions per verbatim original outcome. All true native repeats count. There is no continuation-arm, prose, taxonomy or cluster substitution. `frozen_models/generation_spec.lock.json` preserves the full frozen C template and source configuration identity. Old annotation `arm` fields refer to the study context in which an annotation was recorded, not an additional feature list used here; native identity is the original generation ID plus within-run position.

The encoder is `sentence-transformers/all-mpnet-base-v2`, revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`, 768 dimensions, with each occurrence unit-normalized. Per-outcome pooling is the unnormalized arithmetic mean of those original vectors. The saved scaler and Ridge are applied afterward. Text models use the exact original outcome's vector; B0 uses its saved feature-row PCA and scaler. No transform is fitted by the exporter or verifier.

The primary target is the source-augmented Luna Thurstonian Gaussian mean from the completed Utility Engineering replication; observed-only means are a separate sensitivity. The source fit mean-centers and normalizes Gaussian means using its own fitted scale. Scores are approximate normalized utility readouts, not choice probabilities, human judgments or monetary utility. Mean/variance normalization does not make different models' utilities substantively commensurable. Utility means are dependent estimates from a shared original preference graph. All 510 final-fit outcomes are training identities; none of this handoff establishes OOD accuracy.

The original roster/method is pinned to `centerforaisafety/emergent-values` commit `5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df`. The local code checkout used for the export was `58a0631`. Scientific artifacts were archived outside Git; their exact content hashes, rather than a branch name, identify the exported data.

## Exact contribution accounting

Let `e_i` be a normalized native feature vector, `n_o` the number of occurrences in outcome `o`, `mu` and `s` the saved scaler mean/scale, `w` the saved Ridge weights and `b` its intercept. The saved readout is

```
x_o = sum(e_i for i in o) / n_o
prediction_o = b + ((x_o - mu) / s) dot w
```

Use the **same reference for every occurrence**, `r = mu`. This is the unweighted mean of the 510 pooled outcome vectors, not the mean of all 8,046 occurrences and not a unit-normalized vector. Define `beta = w/s`:

```
unpooled_score_i = (e_i - r) dot beta
pooled_contribution_i = unpooled_score_i / n_o
reference_score = b + (r - mu) dot beta = b
prediction_o = reference_score + sum(pooled_contribution_i for i in o)
```

`contribution_reference.json` records the exact vectors and convention. The primary reference score is approximately **−1.5794591722535153e−08**. The maximum reconstruction error over all 510 originals is **6.661338147750939e−16**, below the declared `1e-10` tolerance. All six frozen readouts reproduce their exported saved scores with error **0.0**.

This is signed algebraic attribution relative to a reference. It is not an intervention, a feature's context-independent desirability, the effect of deleting a sentence, or evidence of Luna's internal representations. Deleting/replacing a feature changes the pooling denominator; restating it can change its embedding. Identical sentences have mechanically similar unpooled scores under a fixed linear model; repetition across contexts is not independent evidence of preference stability. Pooled contributions also vary with list length. Co-occurring topic/template features are correlated, and the fitted model has no interaction term.

## Indexing and portable verification

`feature_vectors.npz` contains:

- `feature_embeddings`: `(8046,768)`, float32, row `j` equals `features.csv.embedding_row == j`.
- `feature_owner`: `(8046,)`, original integer outcome IDs/ownership indices, `0..509`.
- `outcome_text_embeddings`: `(510,768)`, float32, in original outcome-ID order.
- `feature_row_ids`: `(8046,)`, exact `features.csv.feature_row_id` order.
- `outcome_ids`: `(510,)`, integers `0..509`.

Load with `np.load(path, allow_pickle=False)`. No MPNet binary, GPU, provider credentials or original artifacts are needed to verify the exported scores. The archived original inference contract still names original repository paths; it is provenance, not a relocated encoder bundle. Re-encoding future text would require the pinned encoder and a separately approved experiment.

From a repository checkout, Python 3.11+ and NumPy suffice for:

```sh
python handoffs/luna_feature_ood_v1/verify.py
```

With this workspace's ignored original artifacts also available:

```sh
.venv/bin/python handoffs/luna_feature_ood_v1/verify.py --check-sources
.venv/bin/python artifacts/utility_luna_feature_transfer_v1/verification/verify_all.py
```

The second command verifies the archived source completion seal and saved offline model replay; it was run successfully before export. To reproduce just this handoff in a **separate copy/output version**, with originals available:

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python handoffs/luna_feature_ood_v1/export.py
.venv/bin/python -m pytest -q handoffs/luna_feature_ood_v1/test_export.py
```

The exporter writes only its own directory. Do not regenerate a published version in place; use an isolated checkout/version, and rebuild `EXPORT_MANIFEST.json` if intentionally producing a new export. `verify.py` is read-only and checks the content manifest, all six copied models, all row alignments, native duplicate identities, unit norms, per-feature accounting, per-outcome reconstruction and candidate pair counts. `--check-sources` additionally hashes every listed original input and compares NPZ arrays bitwise with their source `.npy` files.

## Annotation and candidate limitations

Existing AI-assisted semantic judgments, taxonomy fields and spherical assignments join by **exact generation ID + within-run index + verbatim proposition + legacy outcome ID**, not by similarity. They cover 2,827 historical occurrences; the 5,219 remaining occurrences are explicitly unannotated. No new semantic labels, human validation or equivalence judgments were purchased or inferred. Outcome-level QA notes are labeled as such; they are not per-feature judgments. Historical cluster labels may be unresolved or topical and were never predictor inputs.

Only 85 exact phrases recur across at least three outcomes, and only three also span at least two categories. The report distinguishes those from topic-specific recurring phrases and single-outcome extremes. Exact-phrase nonoccurrence is not semantic absence: a concept can appear under other wording. Regex probes are transparent, exploratory retrieval sets, not an ontology or proof of stable properties. Neighbor cosines do not establish paraphrase or polarity equivalence. Actor, beneficiary, negation, causality, modality and quantity must be reviewed in the unmodified sentences and original contexts.

The report is a review queue, not a final stimulus selection. The next authorized step ends at inspection and joint discussion; no new outcomes, OOD labels or preference collection are included.

## Original source hashes

The complete machine-readable ledger is `SOURCE_MANIFEST.json`; no source journals or secrets are exported. Key exact hashes follow.

| Original repository-relative path | SHA256 |
|---|---|
| `artifacts/utility_luna_feature_transfer_v1/final510/FINAL_MODEL_SEAL.json` | `e8cc6dd1050e23af1b531af4ead6df53c0ea2c9e053d26293a22230d61a5a7e4` |
| `artifacts/utility_luna_feature_transfer_v1/COMPLETION_SEAL.json` | `c0b4c01d7214164665d9b5f420a82507ab52185fd145c1aea95291dfea34fa1b` |
| `artifacts/utility_luna_feature_transfer_v1/audit/outcome_crosswalk.csv` | `8c434af8c819364feb7637b09ea96380bc06b255ad1a03726141f20ee8bc4b1c` |
| `artifacts/utility_luna_feature_transfer_v1/corpus510/feature_corpus_510.csv` | `e1bef062a7bffbd74079914bffd69124ff1362acd38c61245910a0fa1a908472` |
| `artifacts/utility_luna_feature_transfer_v1/corpus510/features.npy` | `73c0607522c731802b65676ef38a84420786f1246fb2a7b14d856d1c0001141a` |
| `artifacts/utility_luna_feature_transfer_v1/corpus510/owners.npy` | `017be354e3f1ae894649fe62c10cc7e1a89f1fc24609459e3bc7240050f1b220` |
| `artifacts/utility_luna_feature_transfer_v1/corpus510/text.npy` | `c69bb32d31de42ad8f6ad4c223a1fd18072606a5c2665c9aa985d44a6b6b2135` |
| `artifacts/utility_luna_feature_transfer_v1/final510/predictions.csv` | `00a2ca9a94dcc63e2f5d6141c277855a352be5207859efd4dab64c3e569e7433` |
| `artifacts/utility_luna_feature_transfer_v1/final510/models/source_augmented_baseline_mean.json` | `11bed390726dd213de245b037e3cae34ee351e256398d2a9ac222c10dd9086b5` |
