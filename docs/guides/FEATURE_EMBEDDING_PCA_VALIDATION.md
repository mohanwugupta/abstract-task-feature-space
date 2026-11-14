# Feature embeddings, PCA and utility validation

This implements `PRD_Feature_Embedding_PCA_Utility_Validation.md` as a separately versioned offline experiment. The completed analysis uses the existing 60 outcomes, 120 `screen_C_fewshot` generations and 944 verbatim propositions. It makes no new feature-generation, preference, utility or paid API calls. The existing Luna-generated source outputs and original analyses remain intact.

Read [the results](../reports/EMBEDDING_PCA_VALIDATION_REPORT.md) first. The configuration is [configs/utility_feature_embedding_pca.json](../../configs/utility_feature_embedding_pca.json), code is in [embedding_pca](../../feature_space_pilot/utility_validation/embedding_pca), and the implementation record is [the scratchpad](../notes/scratchpad_feature_embedding_pca_validation.md).

## Run the completed analysis offline

From the repository root:

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage audit
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage embed
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage interpret --seal
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage predict
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage preferences
.venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage report
```

`interpret` without `--seal` produces a reviewable draft. Complete utility-free review before sealing. `predict` refuses target access without a matching semantic seal, unchanged interpretations and intact output hashes. Audit hashes the released target files as bytes; it does not parse their values. The semantic inventory whitelists source/provenance fields and excludes utility values and utility-rank sampling bins. No prior 23-family labels or rules are new predictors.

The new output root is `artifacts/utility_embedding_pca/feature_embedding_pca_v1/`. Embeddings, semantic reports, predictions, preferences and synthesis have immutable content-addressed records. `semantic_seal.json`, `prediction_pointer.json`, `preference_pointer.json` and `final_report_pointer.json` identify the completed stages. Presentation and replay indexes can advance to corrected revisions; every prior index is archived unchanged and all actual report/fit/receipt contents remain immutable. The first synthesis draft remains preserved separately, including its original `report_pointer.json`; the final report fixes figure layout and prose spacing without changing any scientific fit. Existing analysis files and three budget ledgers are read-only inputs. Changing frozen configuration or semantic interpretations requires a new separately documented run, rather than overwriting this one.

The offline explorer is a self-contained HTML file. Open it directly; there is no server or external JavaScript dependency. Each model has its own explorer. Both expose 944 sentence rows, 20 PCs, both 15-sentence poles, near-zero examples, outcome contributions, category filters, score filters, exact-text search and CSV download.

## First installation on a new machine

The original source receipts, crosswalk, reconstruction tables and completed cohort must be materialized under their frozen paths. These cannot be replaced with synthetic sentences or regenerated to approximate the totals. `audit` validates exact counts, joins and source hashes against the preserved run.

The project environment runs analysis and tests. Sentence inference uses an isolated environment because the original project environment had incompatible Hub/Transformers packages and a broken torchvision import. This avoids changing existing project packages.

```bash
.venv/bin/python -m venv artifacts/utility_embedding_pca/python_deps/inference_env
artifacts/utility_embedding_pca/python_deps/inference_env/bin/python -m pip install -r requirements/requirements-utility-embedding-inference.lock.txt
```

The lock is the actual complete inference environment, including Torch 2.8.0, Sentence Transformers 5.1.2, Transformers 4.56.1 and Hugging Face Hub 0.35.3. Wheel availability is platform-specific; a different device/library environment needs a new numeric replay check and a separately documented run.

Download only the selected public model files once, while online:

```bash
.venv/bin/python - <<'PY'
from feature_space_pilot.utility_validation.embedding_pca.inputs import read
from feature_space_pilot.utility_validation.embedding_pca.embeddings import model_files
config = read('configs/utility_feature_embedding_pca.json')
for name in config['models']:
    model_files(config, name, allow_download=True)
PY
```

Then run the offline commands above. The embed CLI dispatches automatically to the isolated inference environment. Missing or changed weights cause an error; there is no alternative model or synthetic empirical fallback. The analysis does not read API credentials.

The frozen models are [all-mpnet-base-v2](https://huggingface.co/sentence-transformers/all-mpnet-base-v2) at `e8c3b32edf5434bc2275fc9bab85f82640a19130` (768 dimensions), and [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) at `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (384 dimensions). Revisions were resolved from public repository metadata before inference. Model weights, tokenizer, pooling/config files, exact package versions, normalization, row order and embedding hashes are recorded in each embedding manifest. The method follows standard [Sentence Transformers inference](https://sbert.net/docs/package_reference/sentence_transformer/model.html), using local CPU inference, no fine-tuning and no prompt prefix.

## Method and data separation

Feature sentences are embedded alone and L2-normalized. Individual sentences determine PCA axes, with centering but no coordinate z-scoring or whitening. Outcomes average their own projected sentences across the two native generations. Repeated propositions are independently elicited observations; more verbose outcomes receive more primary PCA fitting weight. Equal-total-weight-per-outcome PCA is a separately labelled descriptive sensitivity.

The global 944-row PCA is a utility-free descriptive map. Prediction refits PCA to training sentences within every outer and inner fold. All models share 30 leave-one-source-category-out folds. Inner five-group CV jointly chooses K in {2, 5, 10, 20} and Ridge alpha in {0.1, 1, 10, 100}, subject to training rank and fold-size limits. Scalers and constant-coordinate filtering use training outcomes only. Fold JSON preserves exact training indices, means, axes, eigenvalues, selection losses, fitted scalers, coefficients and intercepts.

The eight models are training mean, proposition quantity, and direct outcome-text / mean-feature / feature-PCA Ridge for each embedding model. Ninety-nine category-block label permutations repeat supervised selection and fitting. Fixed label-free PCA/scaler/linear operators are cached exactly; permutation loss references and tail probabilities have separate names. Category-block uncertainty resamples fixed OOF errors and is conditional on this utility-stratified cohort and the released point targets.

Preference analysis filters to observed GPT-4o comparisons, checks source splits, handles orientation and both kinds of ties, and never fills missing edges. Additional released-holdout fits exclude both endpoints’ whole categories from PCA, scaling, fitting and inner tuning. The original targets were globally estimated using overlapping preference records: reconstruction is not a new independent preference experiment. Scalar score rankings are transitive by definition.

PC hypotheses are exploratory AI reviews, not independently validated human ratings. One manual-workflow deviation is disclosed: a truncated raw-preference preview occurred after all hypotheses were written but before the seal completed. No interpretations or construction settings changed afterward, and utility values were unopened until seal verification. Computational semantic stages accept no target/preference values; a fully preference-blind manual-review claim is not made.

## Verification and artifact dictionary

```bash
.venv/bin/python -m pytest tests/utility_validation -q
.venv/bin/python -m pytest -q
.venv/bin/python scripts/verify_utility_embedding_pca.py
```

The replay script runs all six stages offline, checks byte-identical cached artifacts, re-embeds every one of the 2,056 feature/outcome/diagnostic vectors locally, and refits every numeric transform and all eight nested/99-null workflows. It checks predictions, all selected parameters and inner folds against the original run, with a 1e-7 maximum absolute tolerance. It also rechecks the 129 source hashes and three original ledgers. The completed replay had zero numerical differences. The completed initial receipt is `verification/offline_replay.json`. The final receipt is content-addressed and identified by `verification/final_replay_pointer.json`; it additionally refits all 104 joint-endpoint edge/model predictions. Earlier receipts remain preserved.

| Output | Meaning |
|---|---|
| `feature_inventory.json`, `input_audit.json` | Exact native sentences, source IDs/response IDs/repetitions/list indices; frozen source and ledger hashes |
| `feature_embeddings/{mpnet,minilm}/` | 944 feature, 60 outcome and 24 diagnostic vectors per model; full weight/tokenizer/environment provenance |
| `semantic/.../PC_INTERPRETATION_REPORT.html` | Primary MPNet explorer; MiniLM has its own subdirectory |
| `pc_feature_scores.csv`, `pc_outcome_scores.csv` | All descriptive sentence × 20 and outcome × 20 scores; not predictive CV inputs |
| `pc_evidence.json`, `nearest_neighbors.csv` | Verbatim extremes/near-zero/outcome contributions and nearest-neighbor evidence |
| `stability.json`, `outcome_balanced_pca.json` | All 30 category-delete matches/subspace angles; equal-outcome-weight sensitivity |
| `semantic_audit.md`, `human_review_worksheet.md` | Frozen polarity/category diagnostics and provisional review worksheet |
| `prediction/.../oof_predictions.csv` | 480 model/outcome predictions, actual utilities, errors, fold, K and alpha |
| `sentence_prediction_contributions.csv` | Per-sentence standardized contributions reproducing each feature-model prediction |
| `permutation_null_metrics.csv`, model JSON | 792 null metric rows, complete selected parameters and 99 predicted vectors per model |
| `preferences/.../` | 1,056 observed-edge rows, 104 joint-holdout rows, 312 model/triad rows; full fits and tie-aware summaries |
| `reports/.../` | Research synthesis, paired comparisons, code/config provenance, handoff and standalone PNG/SVG/PDF figures |
| `verification/` | Offline replay receipts and browser QA; separate from sealed semantic evidence |

Generated artifacts/model weights remain ignored by Git under repository conventions. Keep the source receipts and model caches when moving the analysis; the tracked config, inference lock, code, review hypotheses and documentation describe how to verify/reproduce them. No paid API expenditure was added.
