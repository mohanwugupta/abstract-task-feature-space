# Semantic directionality and role-preservation validation

## 2026-11-10 — Objective and pre-analysis design

Implement `docs/specs/semantic_dir_role_pres.md` as an isolated, local, zero-API-cost methodological gate. Preserve all original source sentences, embedding caches, semantic seal, utility models, preferences and budget ledgers. No new empirical feature generation, preferences, utility model fitting, embedding training, feature families or task-preference pilot.

Freeze 40 manually specified triplets: four conditions × five topics × two variants. Role condition separates actor from beneficiary identity; neither receives a universal evaluative ordering. Enabling/preventing and success/failure each include helpful and harmful target activities. Counterbalance original sentence order and active/passive wording. Every first sentence has its own meaning-preserving paraphrase. AI semantic review is explicit; no human validation is claimed.

Before embedding, freeze all sentences, source-bundle substitutions, review, code/config hashes and decision logic. Parameter-free difference-vector prototypes exclude BOTH held-out topic and held-out template family. Distinct role strata avoid treating identity as valence. Both argument orders yield balanced classes; ties get half credit. All 32 topic-block sign permutations preserve grouping and repeat prototype construction. With five topics and global-sign symmetry, exact p cannot be below 2/32; interpret limited power honestly.

Reuse all 30 frozen training-derived predictive PCA bases per model at K2/5/10/20 and each fold's actual selected K. No global descriptive PCA. Retention is squared projected difference / squared original difference, sign-invariant; compare dimensions using K/D only as a geometric reference. Bootstrap topic blocks of fixed diagnostic errors (1999 resamples); folds are correlated sensitivity views, not independent samples.

Feature substitutions change one native sentence occurrence only, retain full lists and explicit coherence/confound review, and use the original outcome's own held-out-category model as primary. All other frozen folds provide descriptive sensitivity only. No refitting or preference observations. Pooling attenuation is distinguished analytically from PCA projection and regression direction. Expected utility direction is a ceteris-paribus AI judgment about an unambiguous property; ambiguous role changes remain unresolved.

Decision rules are fixed in `configs/semantic_directionality_validation.json` before embeddings. Chance is 0.5; evidence intervals, paired losses and warranted sensitivity determine Proceed / Proceed with safeguards / Hold and repair. Ambiguity alone is not systematic failure; no thresholds are selected from observed scores.

## Implementation and RED → GREEN record

- Added dataset/gold orientation, cosine/retention, cross-topic/template exclusion, grouped null, single-change pooling, frozen-score reversal and gate fixtures before the input/numeric modules. RED: six missing-module failures. GREEN: six tests after implementation.
- Added predictive-fold provenance/global-PCA rejection and unsealed-inference fixtures before analysis/inference modules. RED: two missing-module failures, six passes. GREEN: eight tests.
- Extended coverage to raw dataset revision invalidation, prior-source read-only behavior and inference's text/ID-only inventory. GREEN: ten tests. The isolated seal fixture uses synthetic native provenance only; no synthetic empirical embeddings or utility results are created.
- Added report localization/missing-value fixture before the reporting module. RED: one missing-module failure, ten passes. GREEN: eleven focused tests. Failed prototype/cosine results are never equated with absent information.
- Reviewed all40 generated triplets before inference. Improved the healthcare wait paraphrase to “shorter”; no post-analysis stimulus changes. Class C has no utility labels. Workload and faster unspecified command completion were also marked unresolved before sealing, alongside trust-recipient and actor-class changes. Five warranted bundle cases remain, not nine universally ordered effects.
- Black reformatted all new computation code before the preflight. Measurement code/dependency hashes and the config were frozen before any diagnostic inference. Reporting code is excluded from the measurement seal, but independently hashed with its output manifest; no measurement code changed after sealing.

## Sealed inputs and real local inference

New root: `artifacts/utility_semantic_directionality/semantic_directionality_v1`.
Preflight seal:
`38163242a42e82f81dfc72bb4cad0c9f86b3738041b0fbc842e27dd5dddf1bff`.
The input snapshot verifies848 original artifact/source fingerprints, including129 original source inputs and three budget ledgers. The original944 propositions, embeddings, global PC explorer, CV fits and released preferences are untouched.

MPNet revision `e8c3b32edf5434bc2275fc9bab85f82640a19130` (768D) and MiniLM `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` (384D) are reused exactly, with original pooling, CPU deterministic batching and float32 L2 normalization.138 rows/model =120 controlled sentences +9 native/replacement pairs. Every weight/tokenizer/pooling/package hash and text row is recorded. No downloads, fine-tuning, API calls or alternative embeddings.

Native sentence re-encoding differs from the original cache by at most1.1920928955078125e-7 due to batching/padding, below the predeclared1e-6 comparison tolerance. Frozen-score sensitivity baselines use the original cached vectors exactly; the native re-encode is a check, not a replacement.

## Results and stage localization

MPNet paraphrase closer:35/40; MiniLM20/40. This similarity comparison alone does not identify missing semantic information.

| Stratum | MPNet full / selected PCA | MiniLM full / selected PCA |
|---|---|---|
| Consequence |1.00 /1.00 |1.00 /1.00 |
| Enablement |.90 /.90 |1.00 /1.00 |
| Actor |.00 /.4467 |.00 /.00 |
| Beneficiary |1.00 /1.00 |1.00 /1.00 |
| Success |1.00 /1.00 |1.00 /1.00 |

All prototype training excludes BOTH the test topic and complete test template family. Actor reversal therefore specifically tests active/passive voice transfer as well as topic transfer. Its0/5 result in both full embeddings is a failure of this accessibility diagnostic, not proof that the full vectors contain no actor information. MPNet's improvement under projection reinforces the reader/geometry qualification. Beneficiary identity also changes lexical entity content and is easier than general agent-role binding. Success/failure templates share lexical stems, limiting deep-understanding claims.

Selected-PCA mean squared contrast energy retained, MPNet: actor.0495, beneficiary.0913, consequence.1972, enablement.1924, success.1543. MiniLM: .1238/.1339/.1528/.2485/.1461 respectively. Large magnitude reduction did not reduce selected-PCA accessibility of the four nonactor strata. No global descriptive PCA was used; all30 old predictive bases validate actual training outcomes/features and category separation. Twelve thousand pair/model/fold/K rows preserve provenance and actual K.

All nine feature edits change one occurrence in15–16-sentence native bundles. Averaging reduces the projected edit's norm exactly to1/n; it cannot reverse a single-change linear response through unchanged features. Original own-category-held-out predictions reproduce to1e-8, and standardized PC contributions sum to the frozen score change. All540 model/fold/edit responses are exported; other29 fits are correlated contexts that may have trained on the source outcome.

Five warranted own-fold edits agree with their expected property direction in both models. MPNet changes S01−.0888, S02−.1572, S03−.1398, S05−.1422, S06+.1716. MiniLM−.0357/−.0997/−.0264/−.0182/+.0199. S04/S07/S08/S09 remain without a universal utility ordering. These are synthetic countervailing-property sensitivities, not newly observed GPT-4o utilities. Coherent modal edits are not claims entailed by the original outcome.

## Gate, uncertainty and research interpretation

Frozen recommendation: **Hold and repair**, triggered solely by actor full-space alignment's below-chance fixed-error bootstrap range. The study did not alter its gate or choose a different model after seeing results.

Important limit: actor0/5 gives a degenerate topic-bootstrap range[0,0]; warranted edits5/5 give[1,1]. Neither implies population certainty. Five constructed topics cannot reveal unseen modes through error resampling. All32 topic-block sign assignments have global-sign symmetry, so exact-p resolution cannot beat2/32=.0625. Actor's upper-tail alignment p=1 is not evidence of absent information; other perfect scores have p=.0625, not conventional p<.05 significance.

The tracked researcher synthesis adds an explicitly post-analysis illustrative exact-binomial comparison: under independent Bernoulli sampling,0/5 gives approximately[0,.522] and5/5 gives[.478,1]. The authored/shared-template cases are not IID, so these are not calibrated population bounds either. This illustration changes neither the computational outputs nor the gate. It explains why the hold is conservative and provisional, and why the next step should distinguish a voice-sensitive reader from representation loss before proposing an embedding replacement.

The original generated reports remain immutable. `docs/reports/SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md` provides the more detailed researcher interpretation, including the degenerate-bootstrap and shared-lexical-cue qualifications. No new diagnostic variants, repair, feature-family scheme or actual task-preference pilot were implemented.

## Verification

- Eleven focused tests pass.
- Utility suite: **106 passed in29.06s**.
- Full project suite: **439 passed in150.66s**.
- Black: all eight new Python files unchanged; git diff whitespace check passes.
- Fresh `--stage all --recompute` re-encoded every diagnostic vector, repeated all full/frozen-PCA prototypes and32 grouped nulls, reproduced every score sensitivity, and regenerated all figures and reports. **Every output byte, including verification.json, matched.**
- All848 prior source/artifact hashes and three budget ledgers remain unchanged. Paid API calls0; cost$0.
- Four figures have standalone PNG/SVG/PDF versions. Accessibility and score-sensitivity figures were visually inspected. Report and guide links are checked after documentation integration.

Reproduction guide: `docs/guides/SEMANTIC_DIRECTIONALITY_VALIDATION.md`.
