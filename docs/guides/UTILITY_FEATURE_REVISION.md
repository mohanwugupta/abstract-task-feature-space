# Single semantic-decomposition revision

**Historical November 9 protocol.** The user subsequently authorized a broader
[eight-candidate screen](UTILITY_FEATURE_SCREENING.md) on November 10, with a new
typicality-aware rubric. That screen and its frozen C/E method are the current
workflow. The outputs and pending blind-comparison artifacts described here remain
preserved; they were not falsely marked as a completed human audit.

The November 9 user-supplied revision replaces the **Utility Engineering** prompt
templates for one new run. Human-norm/task prompts and their spending ledger are
unchanged. The original 72 calls, original prompt files and original review
artifacts remain preserved. The revised run uses the **identical 12 outcomes,
`gpt-6-luna`, low reasoning, two repetitions and eight-feature cap**.

The frozen common instructions and prompt variants are:

- [Common semantic decomposition instructions](../../feature_space_pilot/utility_validation/prompts/v2_common.txt)
- [P0: spontaneous properties](../../feature_space_pilot/utility_validation/prompts/P0_v2.txt)
- [P1: systematic decomposition](../../feature_space_pilot/utility_validation/prompts/P1_v2.txt)
- [P2: comparison-relevant decomposition](../../feature_space_pilot/utility_validation/prompts/P2_v2.txt)

Their complete text is also frozen in
[`configs/utility_validation_revised.json`](../../configs/utility_validation_revised.json)
and the revised run's immutable protocol. The user explicitly directed the
revision while the original manual audit was pending. That direction is recorded
as `user_directed_prompt_revision`; no failed human audit was fabricated. This is
revision round one, and a further revision is rejected.

## Completed generation and cost

The fresh retry-inclusive preflight ceiling was **$0.1408272**, plus the original
**$0.0066908** expenditure. The new run completed **72 valid calls, 240 propositions,
72 distinct response IDs, no retries**. All responses identify `gpt-6-luna`.

| Prompt | Original calls | Original propositions | Revised calls | Revised propositions |
|---|---:|---:|---:|---:|
| P0 | 24 | 124 | 24 | 81 |
| P1 | 24 | 57 | 24 | 81 |
| P2 | 24 | 69 | 24 | 78 |
| Total | 72 | 250 | 72 | 240 |

The revised calls used 45,318 input and 11,009 output tokens, accounting for
**$0.0100363** at verified standard prices. Shared cumulative expenditure is
**$0.0167271**, with no unresolved reservations, under the existing **$50 cap**.
No new spending limit was created. The original 139 baseline artifact hashes
were recorded before the revision and verified unchanged afterward.

More or fewer propositions are not evidence of improved semantic features.
Useful-feature yield remains pending genuine blinded review.

## Revised measurement and blind packet

Useful = grounded + nonredundant + not a restatement + informative/reusable.
Evaluation leakage, linguistic facts, invented circumstances and generic facts
also disqualify usefulness. The formula is derived from independent labels;
reviewers do not directly assign an opaque overall score.

The audit includes **every feature in all 144 calls**, rather than sampling
disconnected propositions. This allows exact useful-feature yield per call and
keeps empty calls in the denominator. **490 propositions** require review.
Unreviewed calls have unknown yield; they are never silently assigned zero.

The [blind packet](../../artifacts/utility_validation/study_v2_semantic/comparison/8f62a593118362a2a84e/blind/index.html)
shows anonymous, shuffled calls, exact outcome descriptions and each complete
feature list. It hides original/revised identity and prompt family. A separate
private sidecar retains the mapping for later unblinding. Prior exposure to the
outputs or recognizable styles can still weaken blinding; do not consult the
private key, source outputs, prompts or utility labels while reviewing.

Copy these files to working paths before labeling:

- [Feature labels](../../artifacts/utility_validation/study_v2_semantic/comparison/8f62a593118362a2a84e/blind/features_blank.csv): fill all 0/1 criteria and the reviewer's name.
- [Call confirmations](../../artifacts/utility_validation/study_v2_semantic/comparison/8f62a593118362a2a84e/blind/calls_blank.csv): set `call_reviewed=1` only after inspecting the whole call, including explicit confirmation of empty calls.
- [Review decisions](../../artifacts/utility_validation/study_v2_semantic/comparison/8f62a593118362a2a84e/blind/decisions_blank.json): record the reviewer, human/blinded/utility-blind attestation, recurring reusable properties and actual qualitative examples.

For redundancy, retain one grounded, informative representative of a property
and mark additional duplicates within that call. Do not penalize independent
repetitions in other calls. A quantity property and an entity-kind property may
both be useful; assess them independently. Do not infer evaluation direction or
assume a descriptive feature is evaluatively important.

Anonymous provenance fields must remain intact. The importer checks the entire
frozen call/feature census, preventing omissions, altered propositions or changed
outcome text. Blank labels, missing call confirmations and absent human/blinding
attestations leave the gate pending. The key is not used to report arm-level
interim results while the audit is incomplete.

## Commands and gate

Regenerate the immutable packet and pending comparison report entirely offline:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_revised.json --stage compare-pilot
```

`--stage analyze-pilot` with this revised config routes to the same comparison;
it cannot certify the revision using the old grounding-only gate.

Submit completed labels and decisions:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_revised.json --stage compare-pilot --review-csv REVIEWED_FEATURES.csv --call-review-csv REVIEWED_CALLS.csv --review-decisions REVIEW_DECISIONS.json
```

Before revised generation, the protocol froze these pragmatic “clearly better”
criteria:

- At least **1 additional useful feature per call**, averaged across the 72 pairs.
- Positive useful-yield change in at least **60% of paired calls**.
- A positive lower bound of the **95% outcome-group bootstrap interval** for the
  pooled mean gain, and no negative mean change within any prompt family.
- At least **80% revised grounding** and **less than 10% revised evaluation
  leakage** within every prompt.
- A named blind human reviewer confirms recurring, nontrivial reusable properties
  with actual examples.

Pairing uses the same outcome, prompt and repetition. Bootstrap resampling keeps
all prompts/repetitions of an outcome together. The sample has only 12 outcome
groups; these are pilot decision rules, not a population-level finding.

The evaluated report exports useful yield per call, per-prompt means, pooled and
per-prompt original-to-revised differences, grounding/restatement/redundancy and
informative/reusable rates, intervals and improved-pair fractions. Exploratory
P1−P0 and P2−P0 contrasts within each version assess whether the prompts yield
different amounts of useful semantic information. No utility data enter these
comparisons, and prompt superiority is not selected using held-out utilities.

The gate remains **pending** until review is complete. A final passing comparison
creates both the linked comparison record and Gate 1. The original baseline is
blocked from expansion by the study's frozen revision policy. A legacy grounding
pass alone cannot advance the revised run. A failed comparison stops this
revision; it does not trigger another prompt search.

**The 60-outcome experiment has not been started.** If the revised audit passes,
stop prompt development. The next substantive question is whether the resulting
semantic representation explains held-out utility, using the later scientific
gates documented in [the main implementation guide](UTILITY_FEATURE_VALIDATION.md).
