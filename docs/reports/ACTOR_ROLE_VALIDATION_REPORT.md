# Actor-role and grammatical-voice validation

**Recommendation: Hold actor-dependent claims.** The new controlled data show partial actor information, but not a reliable voice- and template-general readout. The failure cannot be explained solely by the old prototype, label errors, or PCA. It also does **not** prove that the embeddings contain no actor information.

The next targeted safeguard is an explicitly validated actor–action–recipient representation before relying on actor-dependent preference explanations. That repair and the actual task-preference pilot were **not** implemented in this experiment.

[Complete computational report](../../artifacts/utility_actor_role/actor_role_v1/reports/ACTOR_ROLE_VALIDATION_REPORT.md) · [Reviewed 80-sentence dataset](../../data/utility_validation/actor_role_pairs.csv) · [Stimulus review](../../artifacts/utility_actor_role/actor_role_v1/stimulus_review.md) · [Reproduction guide](../guides/ACTOR_ROLE_VALIDATION.md)

## First, audit the previous five failures

All five old actor labels and active/passive paraphrases correctly identify the actor. No label reversals were found. Two design limitations matter:

- Changing actor also changed recipient: assistant→user and user→assistant were sender/recipient reversals, not an isolated actor manipulation.
- Each topic/event had only one voice. Topic, voice and wording were coupled, and the prototype trained on the opposite voice under the old template exclusion.

The [prior-case audit](../../data/utility_validation/actor_role_prior_audit.json) was completed **before** creating the new stimuli. The original results remain unchanged; the audit qualifies their interpretation rather than erasing the failures.

## New controls and evaluation

Twenty base events span healthcare, cybersecurity, finances, communication and ordinary task completion. Each has four actor × voice variants: assistant/user acts, in active/passive form. Action, object and a third-party recipient remain fixed. Both potential actors appear **exactly once** in every sentence; actor variants within a voice have identical word multisets. Mere actor presence or frequency cannot solve classification.

Two wording families counterbalance whether the actual actor is mentioned first or second. They are distributed across topics and actions. The explicit contrast/negation constructions are deliberately controlled and artificial; these results do not cover all natural grammatical forms. Review is AI-assisted, without independent human validation.

The exact dataset, labels, protocols, alpha grid, source artifacts, code and decision rules were sealed before inference: `0f6bd30a3cabdc7aea7376da5884eef0ae27c6eb6098adeea2bf8dfaf4527fc8`.

The study compares an opposite-voice unit-difference prototype, a voice-balanced prototype, and a regularized linear actor classifier. The classifier predicts assistant+1/user−1, using training-only scaling and nested regularization selection. It is a semantic probe, **not utility fitting**. Prototypes receive both paired candidate sentences; the classifier predicts an individual sentence's actor. That distinction matters when interpreting their results.

All models reuse the original pinned MPNet/MiniLM vectors and all 30 original predictive PCA bases at their previously selected K. No embedding or PCA was trained on these labels. PCA views are averaged within a sentence before uncertainty estimation, not treated as 30 independent samples.

## Actor identity is partially accessible, but transfer remains limited

Linear-probe balanced accuracy:

| Evaluation scope | MPNet full | MPNet PCA | MiniLM full | MiniLM PCA |
|---|---:|---:|---:|---:|
| Held-out topics; both voices trained | **75.0%** | 54.3% | 62.5% | 53.2% |
| Held-out topics; active→passive | 60.0% | 53.6% | 52.5% | 52.4% |
| Held-out topics; passive→active | 55.0% | 51.3% | 52.5% | 50.8% |
| Held-out events; both voices trained | 78.8% | 54.9% | 58.8% | 52.8% |
| Held-out template; both voices trained | 45.0% | 45.6% | 42.5% | 49.9% |
| **Joint held-out topic and template** | **46.3%** | **45.4%** | **36.3%** | **49.1%** |

MPNet's 75% topic-held-out result has a base-event bootstrap range of `[65%, 85%]` and event-block permutation p=0.01. Its active and passive accuracies in that protocol are 77.5% and 72.5%. However, communication is at chance, and transfer to an entirely untrained voice is weaker: active→passive p=0.06; passive→active p=0.20. The joint topic/template result has range `[41.3%, 50.0%]` and p=0.93, failing the predeclared progression criteria.

The original paired prototype is no longer uniformly unsuccessful. With both voices available across training topics, MPNet reaches 72.5% for the opposite-voice prototype and 80% for the balanced prototype. This shows that the old 0/5 outcome did not establish an absence of actor information. It does not establish unrestricted role understanding either: those full-space paired readers fall to 27.5% and 15% on joint topic/template transfer.

[All three readers and all ten scopes, including voice-specific results](../../artifacts/utility_actor_role/actor_role_v1/reports/reader_transfer_results.md)

## PCA loss depends on the reader

For the unpaired MPNet linear classifier, PCA reduces held-out-topic accuracy from 75.0% to 54.3%: **−20.7 percentage points**, with paired event-bootstrap range `[−31.0, −10.5]` points. This is a meaningful accessibility loss for that reader and protocol.

It is not evidence that PCA uniformly destroys actor distinctions. Paired MPNet prototypes improve under PCA on known wording families:

| MPNet protocol | Full opposite-voice prototype | PCA opposite-voice prototype | Full balanced prototype | PCA balanced prototype |
|---|---:|---:|---:|---:|
| Held-out topics; both voices available | 72.5% | 91.7% | 80.0% | 93.6% |
| Held-out topics; active→passive | 85.0% | **99.2%** | 85.0% | **99.2%** |
| Held-out topics; passive→active | 60.0% | 84.2% | 60.0% | 84.2% |
| Joint topic/template holdout | 27.5% | 37.0% | 15.0% | 28.6% |

A paired contrast can remove event-specific background and exploit a small direction that is difficult to turn into a stable absolute sentence classifier. Projection can improve that reader's geometry without adding information. The distinction between paired discrimination and unpaired classification prevents attributing all failures to one stage.

Full-space transfer is not consistently reliable either, so the evidence does **not** support the narrower conclusion “full embeddings solve actors; only PCA needs a safeguard.” The joint wording/template failure affects all readers, and a role-sensitive safeguard needs independent validation.

## Same-event transfer is explicitly separate

For MPNet's linear classifier, training on active descriptions and testing passive descriptions of the **same** 20 events gives 57.5%; the reverse gives 62.5%. These are familiarity controls, not unseen-event results. Held-out-event cross-voice accuracies are 55.0% and 57.5%; held-out-topic cross-voice accuracies are 60.0% and 55.0%.

Every partition records same-event overlap, held-out topic/template flags, allowed training/testing voices and embargoed rows. The template-only analysis permits topics to recur. Only the joint protocol excludes both topics and templates; neither separate test is described as joint validation.

## Voice geometry and concrete failures

For full MPNet vectors, changing voice at fixed actor has mean Euclidean distance **0.401**, versus **0.214** for changing actor at fixed voice. MiniLM values are **0.347** and **0.104**. Actor-contrast cosine alignment across voices averages **0.477** for MPNet and **0.151** for MiniLM.

These geometric differences are descriptive. A larger voice shift does not imply that the smaller actor direction is missing; paired prototype results directly demonstrate why cosine or distance alone cannot decide that question.

[Individual failed/inconsistent predictions](../../artifacts/utility_actor_role/actor_role_v1/reports/failure_analysis.md) retain the exact sentence, true actor, voice, template, event and predicted actor. The full export includes every prediction and source-basis view, rather than only illustrative failures. [Confusion matrices](../../artifacts/utility_actor_role/actor_role_v1/reports/confusion_matrices.csv) use user/assistant rows and columns; PCA matrices average view counts while preserving the real event/sentence denominator.

## Uncertainty, scope and recommendation

Uncertainty resamples **20 whole base events**, keeping all four variants together. Ninety-nine negative controls flip whole-event labels consistently across both voices and repeat all training-only alpha selection and supervised fitting. Cached linear operators are label-free and checked against actual classifier refits; a separate regression test reruns one null assignment independently.

These are authored, shared-template fixtures, not an IID population benchmark. Bootstrap ranges condition on fixed errors and may collapse when observations agree. Event-block null p-values have 0.01 resolution and are exploratory. Source-PCA views are correlated, and the many related protocols are not independent confirmatory studies. Small accuracy differences do not establish which model or reader is generally best.

The predeclared primary MPNet gate required reliable both-voice, bidirectional cross-voice and joint topic/template transfer. Those checks were not all supported; the joint full-space range ends at chance. The resulting **Hold actor-dependent claims** is a conservative methodological recommendation, not proof of missing information or a requirement for a complete theory of semantics. Attribution remains inconclusive: this experiment cannot uniquely separate a sentence-representation limit, reader capacity, and the constructed negation/template shift.

A structured actor–action–recipient channel, validated across independently authored wording, is the next targeted safeguard to consider before actor-dependent preference explanations. No repair, additional preference collection, embedding/PCA optimization or actual task-preference pilot was performed.

## Outputs

- [Researcher handoff and exact commands](../../artifacts/utility_actor_role/actor_role_v1/reports/RESEARCHER_HANDOFF.md)
- [Sealed dataset and labels](../../artifacts/utility_actor_role/actor_role_v1/dataset.json)
- [Preflight and preserved-source fingerprints](../../artifacts/utility_actor_role/actor_role_v1/preflight_seal.json)
- [Every sentence prediction](../../artifacts/utility_actor_role/actor_role_v1/analysis/sentence_predictions.csv)
- [Event-block permutation metrics](../../artifacts/utility_actor_role/actor_role_v1/analysis/permutation_metrics.csv)
- [Regularization/inner-selection audit](../../artifacts/utility_actor_role/actor_role_v1/reports/regularization_audit.csv)
- [Standalone PNG/SVG/PDF figures](../../artifacts/utility_actor_role/actor_role_v1/reports/figures/)
- [Persistent implementation/test record](../notes/scratchpad_actor_role_validation.md)

All **885** prior artifact/source fingerprints, including previous features, embeddings, PCA models, utility results, preferences and budget ledgers, remain unchanged. New API spend: **$0**.
