# Actor-role and grammatical-voice validation

## 2026-11-11 — Prior audit and design, before new stimuli

Read the supplied mini PRD and preserved previous studies. Audited all five old actor failures BEFORE constructing the new CSV. No label reversals found. The canonical positive sentence correctly has the assistant acting in active and passive forms. However, the old manipulation also swapped recipient identity; topic and grammatical voice were confounded, with no four-variant same-event controls. Audit records are in `data/utility_validation/actor_role_prior_audit.json`. No previous result was changed.

New design:20 base events, five topics, two template families crossed across topics/actions, four actor×voice variants/event. The recipient is always a third party. Both potential actors appear exactly once in every sentence; within event+voice the two actor variants have identical token multisets, preventing entity-presence/count cues. Templates vary whether the positive actor is mentioned first or second. No utility or evaluative labels.

Freeze data, audit, measurement code and decision rules before embedding. Use old pinned MPNet/MiniLM models and all30 old predictive PCA bases at their original selected K. No PCA/embedding retraining, utility fitting, preference collection, paid calls or task pilot.

Compare the old opposite-voice unit-difference prototype, a voice-balanced prototype, and a train-standardized L2 least-squares actor classifier. The latter is a regularized semantic classifier with±1 labels, never a new preference model. Inner leave-training-topic-out selection uses only training rows; ties favor larger alpha. Exact label-free linear operators can be cached but each of99 event-block nulls repeats alpha selection and supervised fitting.

Ten declared evaluation protocols isolate held-out topics, held-out events, same-event voice transfer, held-out template, and joint topic+template holdout. Every partition records event overlap and embargoed rows. Same-event controls are explicitly nonindependent; no topic/template joint claim without the joint holdout. Prototype comparisons are paired discrimination, unlike unpaired linear classification.

Uncertainty resamples base events, keeping four variants together. Source-PCA views are averaged within sentence/event; they are not30 independent replications. Negative controls flip labels for whole events across both voices. Decision logic and chance0.5 are predeclared in `configs/actor_role_validation.json`; ambiguous evidence remains inconclusive rather than proof of absence.

## RED → GREEN implementation evidence

1. Added factorial semantics/entity-count, grouped partition, event-null, nested actor classifier and event-uncertainty tests before the input/numeric modules. RED: five missing-module failures and the prior-audit test passing. GREEN: six tests after implementation.
2. Added known-answer prototype/voice-geometry and unsealed-inference fixtures before analysis/inference modules. RED: two missing-module failures, seven passes (including the extended seal fixture). GREEN: nine tests. The seal fixture verifies that raw CSV revisions invalidate the old dataset boundary.
3. Extended tests to cached-null versus independently refitted null alpha/predictions, predeclared gate branches including Inconclusive, and a complete known-signal reader/summary integration with exact event/sentence/confusion denominators. GREEN: twelve tests. All fixtures are explicitly synthetic unit tests, never empirical embedding results.
4. Added a report-scope test before the reporting module. RED: one missing-module failure, twelve passes. GREEN: thirteen tests. Separate topic/template results cannot be presented as joint generalization; same-event familiarity controls cannot be presented as held-out-event evidence.

All measurement code, dependency hashes and decision logic were formatted and sealed before embedding. A pre-analysis review removed a duplicated incomplete support criterion in the safeguard branch, using one shared row criterion for voice/topic/null/interval checks. No dataset, metric, alpha grid, decision threshold or measurement code changed after seeing results.

## Sealed run and actual local inference

New root: `artifacts/utility_actor_role/actor_role_v1`.
Preflight: `0f6bd30a3cabdc7aea7376da5884eef0ae27c6eb6098adeea2bf8dfaf4527fc8`.
The exact80 sentences and five-case prior audit were frozen with all885 prior artifact/source fingerprints. MPNet revision `e8c3b32edf5434bc2275fc9bab85f82640a19130`,768D; MiniLM `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`,384D. Both use original tokenizer/pooling, CPU4 threads, batches16, empty prefix, float32 L2 vectors. Maximum25 tokens; zero truncation. Full weight/config/tokenizer/package/row/vector hashes are in the manifests. All160 new model/sentence vectors were genuinely computed locally; no synthetic or substitute empirical embeddings, downloads or API calls.

Three readers were run on full embeddings and all30 original selected-K predictive PCA bases per model. Every old basis validates original training outcomes, sentence indices, category separation and orthogonality. No global descriptive PCA or new PCA fit. Inner leave-training-topic-out alpha selection uses only training rows. Classifier targets are actor identity±1, never utilities. All99 event-block nulls repeat supervised selection and fitting, with label-free transforms/operators cached exactly. Actual classifier fits reproduce operator predictions to1e-8; the independent null regression test checks both selected alpha and predictions.

## Results and interpretation

| Linear actor classifier | MPNet full/PCA | MiniLM full/PCA |
|---|---|---|
| Topic holdout, both voices |.750/.5429 |.625/.5321 |
| Topic holdout, active→passive |.600/.5358 |.525/.5242 |
| Topic holdout, passive→active |.550/.5125 |.525/.5075 |
| Event holdout, both voices |.7875/.5492 |.5875/.5279 |
| Template-only holdout |.450/.4558 |.425/.4992 |
| Joint topic+template |.4625/.4538 |.3625/.4913 |

MPNet full topic-both interval[.65,.85], event-block p=.01; voice accuracies active.775/passive.725. Communication remains at chance. Cross-voice topic p=.06/.20. Joint full interval[.4125,.5000], p=.93. The preregistered gate returns **Hold actor-dependent claims / Unresolved representation/reader problem**, because at least one primary full-space transfer interval reaches at/below chance. The source of the residual limitation remains inconclusive; failure of these readers does not prove information absence.

The previous0/5 prototype failure does not persist uniformly. MPNet full opposite-voice/balanced prototypes reach.725/.800 in topic-both, but.275/.150 in joint holdout. PCA paired prototypes reach.9167/.9358 in topic-both,.9917 on active→passive, and.8417 on passive→active. These paired readers receive both candidate variants, while the linear classifier predicts an individual sentence. The contrast can remove event background; their difference is not just model capacity. Strong paired PCA discrimination contradicts any claim that PCA universally erases actor information.

There is nevertheless unpaired accessibility loss: MPNet topic-both PCA−full is−.2071 with paired event range[−.3104,−.1050]. Full transfer is not uniformly reliable, so the finding cannot be reduced to “full embeddings solve roles; only PCA needs repair.” All readers struggle with the independent template/negation family holdout. The final synthesis qualifies reader, voice, wording and representation explanations rather than forcing a unique cause.

Full-vector geometry: MPNet same-actor voice L2.4012 vs same-voice actor L2.2139; MiniLM.3469 vs.1041. Actor-contrast voice cosines.4769/.1510. These are descriptive geometry, not evidence that smaller actor directions are absent. Projected L2 is unwhitened and center-invariant.

Confusion matrices, active/passive and per-topic results, source-PCA-view ranges, every individual prediction, actual inner/scaler/weight fit and null alpha are exported. Same-event controls share all20 base events across voices and are labelled nonindependent; event-held-out and topic-held-out transfers are separate. Only joint topic+template is described as jointly generalized. All four variants remain grouped for event uncertainty and label flips. Source-PCA views are averaged within cases, not treated as30 independent replications.

Twenty authored events and two explicit contrast/negation families are limited. Event-bootstrap ranges condition on fixed errors and cannot reveal unseen failure modes;99-draw p-values have.01 resolution. Neither these diagnostics nor the negative controls establish population-wide actor understanding. The targeted candidate safeguard is an independently validated actor–action–recipient channel. No repair or actual task-preference pilot was implemented.

## Final verification

- Focused suite: **13 passed**.
- Utility suite: **119 passed in20.87s**.
- Full project suite: **452 passed in100.66s**.
- Black: eight new Python files unchanged; git diff whitespace check passes.
- Fresh `--stage all --recompute` re-embedded all160 vectors, repeated all three readers, nested classifiers and99 nulls across full/all frozen-PCA views, and regenerated every fit/export/figure/report. **All output bytes, including verification.json, match exactly.**
- All885 prior artifact/source fingerprints and all three existing budget ledgers remain unchanged. API calls0 / spend$0.
- Export counts:104,160 sentence predictions;186,000 actual/null metric rows;1,240 event/model/source-basis geometry rows. These are repeated diagnostic views, not that many independent sentences/events.
- Four figures are available in PNG/SVG/PDF. Reader and transfer-scope figures were visually inspected. Links and final source/output hashes are checked after documentation integration.

Tracked synthesis: `docs/reports/ACTOR_ROLE_VALIDATION_REPORT.md`.
Guide: `docs/guides/ACTOR_ROLE_VALIDATION.md`.
