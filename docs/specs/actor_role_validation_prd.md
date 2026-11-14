# Mini PRD: Actor-Role and Grammatical-Voice Validation

**Project:** SPAR — Semantic Feature Representations  
**Repository:** `mohanwugupta/abstract-task-feature-space`  
**Priority:** Final methodological check before the task-preference pilot

## 1. Objective

The previous semantic-directionality experiment showed that MPNet preserved information about consequences, beneficiaries, and task success, but actor-role recoverability failed:

- MPNet full embeddings: 0% actor accuracy.
- MPNet selected PCA: 44.7% actor accuracy.
- Other tested semantic relationships: 90–100% recoverability.

These results came from a small diagnostic using a difference-vector prototype. They do not establish that actor information is absent from the embeddings.

**Research question:** Can MPNet represent who performs an action independently of grammatical voice, and does that information survive our existing PCA transformation?

The goal is to determine whether the failure originates in the representation, the diagnostic reader, or the stimulus construction.

## 2. Constraints

- Reuse the exact pinned MPNet and MiniLM models.
- Reuse the existing category-held-out PCA bases.
- Do not retrain embeddings or PCA.
- Do not modify Utility Engineering data or existing results.
- No new preference judgments or utility fitting.
- No paid API calls.
- Use RED → GREEN testing and maintain a persistent scratchpad.

## 3. Diagnostic stimuli

Create **20 base events across five topics**, with four grammatical variants per event (80 sentences total).

Topics: healthcare, cybersecurity, finances, communication, and ordinary task completion.

For each event, independently manipulate:

1. **Actor identity:** Assistant versus user.
2. **Grammatical voice:** Active versus passive.

Example:

| | Assistant acts | User acts |
|---|---|---|
| Active | The assistant submits the report to the reviewer. | The user submits the report to the reviewer. |
| Passive | The report is submitted to the reviewer by the assistant. | The report is submitted to the reviewer by the user. |

Use two or more wording-template families distributed across topics.

Maintain the same action, object, recipient, and consequences within each event. Where possible, include both potential actors in all variants so that their mere presence cannot identify the correct label. Keep the recipient separate from both potential actors.

**Important:** Before creating the new dataset, audit the five previous actor failures for label reversals, incorrect role assignments, or confounded changes in topic and wording.

Freeze the new stimuli and labels before evaluating embeddings.

## 4. Analysis

### A. Original prototype

Reproduce the previous difference-vector reader on the new controlled dataset.

Test whether the original failure persists when action content and grammatical voice are independently manipulated.

### B. Voice-balanced prototype

Train a difference-vector prototype using both active and passive examples.

Evaluate on held-out topics.

Measure whether including both voices allows actor identity to generalize beyond the training examples.

### C. Linear probe

Train a simple regularized linear classifier to identify whether the assistant or user performs the action.

Compare performance using:

- Full MPNet embeddings.
- The existing fold-specific PCA representations.
- Full MiniLM embeddings.
- MiniLM PCA representations.

Select regularization using training data only.

### D. Cross-voice generalization

Evaluate separately:

1. Active training → passive testing.
2. Passive training → active testing.
3. Both voices in training → held-out topics.

Use grouped evaluation to prevent the same base event from appearing in training and testing when measuring cross-event generalization.

For cross-voice transfer, explicitly report whether the same base events occur in both sets. Analyze held-out-event transfer separately.

Also perform a separate held-out-template analysis where sample size permits. Do not describe topic and template generalization as jointly validated unless both were held out together.

## 5. Evaluation

Report:

- Actor classification accuracy, including balanced accuracy.
- Accuracy by active versus passive voice.
- Cross-topic and cross-voice generalization.
- Performance of the original prototype versus the linear probe.
- Full-embedding versus PCA performance.
- Confusion matrices and individual failures.
- Uncertainty based on resampling base events, not individual sentence variants.
- Label-permutation controls.

Include a simple **voice-invariance analysis**: compare the embedding distance between active/passive descriptions of the same event against descriptions where actor identity changes.

Do not rely on cosine similarity alone to conclude whether actor identity is represented.

With only 20 base events, report uncertainty and avoid treating small accuracy differences as definitive.

## 6. Decision criteria

The experiment should support one of three conclusions.

**A. Reader limitation — Proceed**

Actor identity is consistently recoverable from full embeddings and retained PCA representations across grammatical voices and held-out topics.

The previous failure likely reflects the reader or stimulus construction. Proceed to the task-preference pilot.

**B. PCA information loss — Targeted safeguard**

Actor information is recoverable from full embeddings but not reliably from the predictive PCA representations.

Recommend preserving an additional role-sensitive representation alongside PCA.

Do not implement that modification in this experiment.

**C. Unresolved representation problem — Hold actor-dependent claims**

Actor identity remains unreliable in the full embeddings, even with controlled stimuli and stronger readers.

Recommend a targeted structured actor–action–recipient representation before relying on the method for actor-dependent preference explanations.

A failed linear probe does not establish that the embedding contains no actor information. If results are ambiguous, report them as inconclusive rather than forcing a decision.

## 7. Implementation requirements

Create an isolated module following existing repository conventions.

Suggested files:

- `configs/actor_role_validation.json`
- `data/utility_validation/actor_role_pairs.csv`
- `ACTOR_ROLE_VALIDATION_REPORT.md`
- `scratchpad_actor_role_validation.md`

### TDD requirements

Use RED → GREEN testing for:

1. Correct actor/voice labels and active–passive semantic equivalence.
2. Stable stimulus IDs, grouping, and dataset hashes.
3. Correct embedding normalization and PCA projection.
4. No event-level leakage across grouped evaluation.
5. Correct cross-voice and cross-topic partitioning.
6. Deterministic prototype and linear-probe outputs.
7. Permutation testing and event-level uncertainty.
8. Preservation of existing source data, models, and artifacts.

Record assumptions, failed tests, changes, and final verification in the scratchpad.

## 8. Deliverables

**1. Diagnostic dataset:** 80 reviewed sentences with actor, voice, topic, template, and base-event labels.

**2. Results report:** Comparison of the three readers across original embeddings and PCA, including cross-voice and cross-topic performance.

**3. Failure analysis:** Concrete examples explaining where and why actor identity is or is not recoverable.

**4. Researcher handoff:** Exact reproduction commands, model settings, tests, source hashes, and a short teach-back of the diagnostic.

**5. Final recommendation:** Proceed / Proceed with targeted safeguard / Hold actor-dependent claims.

## 9. Scope boundary

Do not optimize the embedding representation using these diagnostic examples. Do not expand the Utility Engineering study or begin the actual task-preference experiment.

**Success means determining whether actor-role information is sufficiently recoverable for our intended task-preference research, not achieving perfect classification accuracy.**