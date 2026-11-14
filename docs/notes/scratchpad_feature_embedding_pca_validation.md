# Feature embeddings, PCA and Utility Engineering validation

## 2026-11-10 — Objective and frozen design

User corrected the preceding filename and explicitly requested
`PRD_Feature_Embedding_PCA_Utility_Validation.md`. Stop further separation work;
its already sealed offline snapshot and409 passing tests remain preserved.

Read the new PRD, prior utility/preference guide, completed60-outcome report,
scratchpad and tested Ridge/category/preference infrastructure. Keep the exact
60 outcomes /120 calls /944 native propositions. No new features, preferences,
utilities, neural training, paid API calls or ledger writes. Prior23-family labels
and rules are prohibited from new predictors.

Models resolved against public Hugging Face metadata (not guessed):
MPNet e8c3b32edf5434bc2275fc9bab85f82640a19130 (768 dimensions), MiniLM
1110a243fdf4706b3f48f1d95db1a4f5529b4d41 (384). Official model cards and
SentenceTransformer documentation checked. Download only selected public weights,
tokenizer/pooling/config files to a new workspace cache; local CPU inference.
Project environment has Torch2.8.0 /SentenceTransformers5.1.2 /Transformers4.56.1
but an incompatible Hub2.3.0. A task-local Hub0.35.3 overlay avoids changing the
project environment. Record all package/file hashes and actual settings.

Frozen config `configs/utility_feature_embedding_pca.json`: normalized original
sentences alone, deterministic batches16, CPU4 threads; feature-level centered
PCA, no coordinate z-scoring or whitening. Descriptive global20-PC explorer,
minimal-pair/nearest-neighbor audit, outcome-balanced sensitivity,30 category-
delete stability fits, optimal loading assignment and subspace angles. Semantic
report/interpretation hashes must be sealed before target loading.

Prediction: identical30 whole-category outer folds; training-only inner5-group
folds jointly choose K2/5/10/20 and alpha.1/1/10/100. Baselines: mean, original
proposition quantity, outcome-text/mean-feature/feature-PCA Ridge for BOTH models.
Fold-local PCA fitted solely to training feature rows, never global axes.
Sentence and standardized contributions must reproduce outcome scores/predictions.

99 null draws move utility labels as whole equal-size category blocks while
leaving outcome/sentence bundles intact. All supervised fitting and tuning repeat
for each draw. Cache label-free fold transforms and exact Ridge linear prediction
operators so the complete workflow can be repeated without redundant decompositions.
Test operator predictions against the existing fit_ridge/predict_ridge routines;
no held-out utility enters an inner loss or fitted scaler. Null mean/median MAE
and tail p-value are separate fields, correcting the prior misleading label.

Preference evaluation reuses observed-only edges and source splits, with joint-
endpoint category exclusion extending through PCA/scaling/tuning. Expected prior
counts132 edges/13 holdout/39 triads/28 resolved/two cycles must be verified, not
assumed. Scalar transitivity is not validation; tied predictions remain explicit.

## 2026-11-10 — Implementation and RED → GREEN evidence

Implemented the new package without altering the earlier family-rule analysis:
`inputs.py`, `numeric.py`, `embeddings.py`, `semantic.py`, `prediction.py`,
`preferences.py`, `report.py`, and the six-stage CLI. Added a separately executable
fresh-replay verifier, a frozen inference lock, reproduction guide and research
report. Earlier Experimental Separation edits remain preserved; work did not
continue on that superseded request.

1. Inventory/PCA/operator fixtures began RED with the missing package/modules;
   implementation produced four passing tests. Fixtures distinguish feature-row
   PCA from outcome-mean PCA, verify centering/explicit weighting and commutative
   projection/pooling, and match the existing Ridge solver to1e-11.
2. Embedding dimension/normalization/missing-model fixture was RED before the
   module; five tests passed after implementation. A missing model cannot create
   cached empirical vectors. Real weights were downloaded and pinned, not faked.
3. Semantic evidence/stability fixture was RED before the module. Two extra
   parentheses initially caused a SyntaxError; corrected before execution.
   Six tests then passed. Sign/permutation matching and a rotated degenerate
   subspace have different expected stability behavior; exact source sentences
   remain intact at both extremes.
4. Nested selection and semantic-seal gate fixtures were RED before prediction
   implementation; eight passed afterward. Changing an outer test category's
   utility labels cannot change its predictions. Separately rerunning nested CV
   on a block-permuted target vector matches the cached null workflow.
5. Observed-edge orientation/ties/triads and joint-endpoint category fixtures
   failed with the missing preference module (two failures/eight passes), then
   all ten passed. Both endpoints' full categories are absent from every inner
   and outer training scope, including PCA feature indices.
6. Missing-baseline/paired-error report fixture failed before the report module
   (one failure/12 passes); thirteen passed after implementation. Missing remains
   unavailable, not zero. Sentence contributions reproduce fitted predictions;
   missing outcome sentences raise rather than create zero predictors.
7. Added an isolated synthetic end-to-end semantic stage with target/preference
   reads forbidden, native `</script>` text, repeat byte-hash checks and deliberate
   sealed-artifact tampering. Fourteen tests passed. JSON escaping round-trips
   verbatim source text and the seal detects modification before target access.
8. Extending the fresh-replay script to include joint endpoint fits accidentally
   inserted label-reading setup into the inference worker, referencing undefined
   `run`. The actual verifier failed closed before inference. Added a regression
   fixture: its independent worker must succeed with all target/preference reads
   forbidden. RED was NameError (one failure/14 passes). Removed the misplaced
   setup; all15 focused tests now pass. Joint preference replay remains solely in
   the post-seal parent analysis process. No scientific artifacts were changed.

Analysis tests use the project `.venv`; inference uses only the task-local
isolated environment. The initial Hub0.35.3 overlay alone was insufficient because
of the original torchvision `nms` mismatch; a clean venv resolved both without
changing existing project dependencies. Full package lock is saved in
`requirements-utility-embedding-inference.lock.txt` and the artifact root. Model
retrieval required public network access once. All subsequent construction,
analysis, browser rendering and verification use local files.

## Frozen semantic construction and boundary disclosure

Audit verified exactly60 outcomes /120 completed calls /944 native propositions,
30 categories with two outcomes each. All native repetitions/indices/source
response IDs and original texts are preserved. Inventory hash:
`8c305ad91341cef453dbcdb5b5f2b31ddb249d0888d1e07fa394fc581a5ddcf1`.
Frozen config hash:
`480a04a792c2dcbb96bab6f1d4ed1420b520f5ebbc141da0ec600c4fecb4d5a5`.
No family codes, utility-rank sampling bins or utility targets enter the semantic
inventory.129 frozen source/input hashes and three ledger hashes are checked.

Both real models embedded944 feature sentences,60 original outcomes and24 frozen
diagnostic sentences. MPNet768D, MiniLM384D; all vectors finite, nonzero and
L2-normalized. Maximum native feature length19 tokenizer tokens; zero truncated
features. Exact model/config/tokenizer/pooling hashes and packages are stored in
each embedding manifest. Pooling is the original mean-token Sentence Transformers
module; no fine-tuning, prefixes or utility remapping.

The first unreviewed semantic draft is preserved under
`semantic/7e50f024c42cc2fc0b5e`. Reviewed both15-sentence poles and eight diverse
near-zero cases for each of20 MPNet PCs, then wrote explicit AI hypotheses with
supporting and counterexample row IDs. MiniLM remains without reviewed labels.
No independent human validation is claimed. The final sealed semantic folder is
`semantic/c465698c94489e189bec`, manifest hash
`78b3909303a53b4e8596ff233f8ac7201da3b83c620f026c467b0280303bb0fc`;
review digest `568d04a44bba7bd6d8078bfcd9e3a80072780aefb4ab513bd2dbe2776f2fb42f`.
The target-access receipt verifies this seal before released utility loading.

**Manual-workflow deviation:** an incidental shell preview of the raw preference
file occurred after every interpretation hypothesis was written but before the
seal process completed. The JSON was one long line and the preview was truncated.
No hypotheses, axes, feature sentences or construction settings changed afterward.
No released utility values were read before seal verification. The computational
semantic stages remain target/preference-free; we do not claim a perfectly
preference-blind manual review. This limitation is disclosed in both reports and
the handoff. Existing interpretations will not be retroactively rewritten.

Full descriptive20-PC explained variance: MPNet44.46%, MiniLM42.87%. Several axes
contrast topics; later axes are mixed/uninterpretable. Outcome-level category
statistics include adjusted eta² and499 label permutations preserving category
sizes, rather than sentence-level pseudo-replication. All30 category deletions
were fitted. Maximum20D subspace angles range17.8–85.4° for MPNet and13.6–60.8°
for MiniLM: neither all individual axes nor the entire basis is invariant.
Outcome-balanced fitting gives mean matched loading cosines.9742 and.9897,
respectively, but this does not rescue all axes or validate semantic labels.

Frozen minimal-pair diagnostics flag opposites closer than paraphrases for2/8
MPNet and5/8 MiniLM triplets. In both models, causal-direction and beneficiary
reversals are particularly close. MPNet causal reversal.9116 versus paraphrase
.8950; beneficiary reversal.9173 versus paraphrase.8392. Topic proximity does not
establish evaluative equivalence. No embedding or prompt tuning followed.

## Executed predictive and preference results

Prediction folder: `prediction/a3edc73945a7cf201a95`. All eight models share30
whole-category outer folds, with exact five-group inner selection and local
scalers. PCA is fitted to individual training sentences for every inner/outer
training scope. K and alpha are chosen jointly. The implementation saves all
actual and99-null selections/fits, fold PCA centering/axes/variance/rank, effective
degrees of freedom, coefficient stability,480 OOF rows,792 null metric rows and
per-sentence standardized prediction contributions. Actual operator predictions
match the existing Ridge solver, and all feature contributions reconstruct
held-out predictions to1e-8. All99 nulls repeat supervised tuning/fitting; only
label-free transforms/operators are reused.

| Model | MAE | R² |99-null tail p |
|---|---:|---:|---:|
| Training mean |.8212 |−.0369 |1.00 |
| Feature quantity |.8122 |−.0083 |.10 |
| MPNet original outcome text |.7551 |.0978 |.03 |
| MPNet feature mean |.6312 |.2989 |.01 |
| MPNet feature PCA |.5726 |.4636 |.01 |
| MiniLM original outcome text |.9567 |−.3523 |.65 |
| MiniLM feature mean |.6979 |.1925 |.01 |
| MiniLM feature PCA |.7197 |.1592 |.01 |

MPNet feature PCA versus direct text ΔMAE−.1825, fixed-OOF category-bootstrap95%
interval [−.3341,−.0492]. PCA versus feature mean Δ−.0586, interval
[−.1448,.0411], so incremental PCA benefit is uncertain. MiniLM feature mean/PCA
improve on direct text, but PCA is worse than its mean. No model chosen by outer
results is described as independently validated. Null mean/median MAE and p are
separate;99 draws impose a minimum p=.01. Bootstrap errors condition on these
released point targets and intentionally target-stratified outcomes.
MPNet selected K10 in29 outer folds, K20 once; MiniLM K10 in16, K20 in14.

Preference folder: `preferences/36db196ee7c62c081b17`. Verified132 observed edges,
13 released holdout edges,39 complete triads/28 resolved/two observed majority
cycles. Observed graph has119 resolved edges; released holdout has12. All104
edge/model source-holdout fits exclude both endpoints' entire categories from
PCA, scaling, fitting and inner selection. Pseudolabels and missing edges are
excluded, orientation is preserved, observed/predicted ties and denominators
remain separate. Common-denominator accuracy gives predicted ties0.5 expected
credit without inventing calibrated probabilities or log loss.

MPNet PCA agrees with67/119 graph directions (56.3%),7/12 jointly excluded
holdout directions (58.3%), and all edges in2/28 resolved triads. MPNet feature
mean gives8/12 joint-holdout agreement. Utility MAE improvement therefore does
not establish strong observed-preference reconstruction. Scalar rankings are
transitive by construction and cannot fully reproduce the two observed cycles.
Released utilities were globally estimated from overlapping preference records;
this reconstruction is not a new independent experiment.

## Synthesis, verification and follow-up

Main synthesis and six PNG/SVG/PDF figures are complete. Initial synthesis
`reports/cc5c19e1827946a5f3e5` remains immutable. Visual inspection found the
preference-figure legend obscured two bars. Presentation revision
`reports/7010274ac58fbdaab193` moves the legend outside the data; the final
revision below also repairs prose spacing; no scientific inputs, axes, coefficients or predictions changed.
`final_report_pointer.json` identifies this final presentation; original
`report_pointer.json` preserves the draft pointer. Root report and README link to
the final report, sentence explorer, full fit exports and reproduction guide.

First full validation:93 utility tests and423 project tests passed. An additional
inference-worker regression test now brings focused tests to15; final full-suite
counts are recorded below after the final run. Black check passes all11 new
Python files; git diff whitespace check passes.

Initial six-stage offline replay verified byte-identical cached artifacts and
freshly recomputed all2,056 embeddings, all eight nested workflows and all99 null
predictions/selections with **zero** maximum absolute difference. It rechecked
all129 source hashes and three original ledgers. The final replay additionally
refits all104 joint-endpoint edge/model predictions, uses an immutable
content-addressed receipt and records final stage-pointer hashes.

Both real MPNet and MiniLM self-contained explorers passed headless Chrome tests:
944 rendered rows/points,20 PC choices, both15-sentence extremes, eight near-zero
examples, PC switching, category/outcome/score filtering, verbatim search and CSV
Blob download. Source HTML was never modified; instrumented copies were temporary.
Browser receipt is `verification/browser_qa.json`. Figures were visually checked,
including the corrected preference legend. No paid API calls or cost-ledger
writes occurred. Public packages/weights are the only network dependency.

Recommendation: freeze this representation protocol and assess it on an
independently specified cohort before generalizing. Do not restart prompt
optimization or imply GPT-4o internally uses these components. Independent human
semantic review, polarity limitations, target-stratified sampling and weak
observed-edge reconstruction remain substantive limitations, not hidden TODOs.
No new data collection is part of this implementation.


### Final presentation and replay record

Final synthesis is `reports/e801443be0794f10a3c2`. All scientific stages and
semantic interpretations retain their original hashes. Presentation indexes now
archive every prior pointer under `report_pointer_history/` before advancing the
latest index; prior report contents are never overwritten. A dedicated RED
ImportError/15 passes preceded this index helper; GREEN is16 focused tests.
The regression checks both historical pointer contents and idempotent reruns.
The final synthesis applies the prose-spacing repair and keeps the corrected
figure legend outside the data. Root report links and all480 OOF row identities
have been checked. No further code changes are planned.

Final fresh replay receipt: `artifacts/utility_embedding_pca/feature_embedding_pca_v1/verification/offline_replay_86fa8500f56601b16ba0.json`,
SHA256 `dd2bcab8b6210225e895c3f5b629637f63ad8067d097095cead4b622bd92f93d`. All2056 fresh embedding vectors,
every actual and99-null OOF prediction/selected parameter, and all104 fresh
joint-endpoint edge/model differences match **exactly** (max absolute delta0).
All six cached stages reproduced unchanged artifacts. The receipt binds the
final presentation index and source/semantic/prediction/preference pointers;
all129 original inputs and three budget ledgers remain unchanged. Earlier replay
receipts and their pointers are preserved. New API calls0 / paid cost$0.

Final utility-validation suite: **95 passed**. Final focused suite: **16 passed**.
Full project suite and whitespace checks are recorded after completion below.

Final full project suite: **425 passed in103.69s**. Final95-test utility suite,
16 focused tests, Black's11-file check and git diff whitespace check all passed.
`verification/validation_receipt.json` records final commands/counts and code,
test, inference-lock, replay and preservation hashes. All acceptance work is
complete; the reported scientific/manual-review limitations remain explicit.
