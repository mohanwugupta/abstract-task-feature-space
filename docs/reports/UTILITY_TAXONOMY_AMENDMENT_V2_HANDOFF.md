# Researcher handoff: taxonomy amendment v2

The current interpretive appendix is [APPENDIX_METHOD_VALIDATION_WITH_TAXONOMY_AMENDMENT_V2.md](APPENDIX_METHOD_VALIDATION_WITH_TAXONOMY_AMENDMENT_V2.md). It preserves the original method-validation appendix as an exact byte prefix, followed by the revised subsection. The complete v1 interpretation is unchanged and remains historical. Its 12-theme taxonomy and corresponding Figure E are superseded for current interpretation by the v2 codebook and supplemental Figure E2; they were not silently replaced.

Read the [standalone subsection](SEMANTIC_TAXONOMY_AMENDMENT_V2.md), [full codebook](SEMANTIC_TAXONOMY_V2_CODEBOOK.md) and [literature rationale](SEMANTIC_TAXONOMY_V2_LITERATURE.md). The versioned run is `artifacts/utility_taxonomy_amendment_v2`; its artifact index links the full evidence trail.

## What changed and why

The old broad themes lacked an adequate inductive derivation, comprehensive decision rules and literature foundation. The PRD's examples were suggestions, not an established taxonomy. A seeded, text-only sample covers all 58 cohort/source-category groups: 116 native propositions from 58 outcomes. Local open-code memos and a sample-to-domain crosswalk document 20 recurring domains, including computation, measurement, composition, temporal quantity, experience and social interaction. A further 24-proposition check refined lexical scope; this was development, not validation.

The mapping keeps domain, ordered event predicates/objects/direction, negation, modality, candidate actor, affected entity, beneficiary, epistemic status and justified local evaluative polarity separately. Beneficiary remains unresolved because the original participant slot does not establish benefit. Cause/prevent distinctions are never collapsed by a shared topic. Multilabel membership, original wording, uncodable cases and ambiguity are retained.

Theoretical comparisons with semantic feature norms, FrameNet/event research, Schwartz and morality-as-cooperation are documented analogies, not imposed codes or evidence that GPT-4o internally uses the categories. The codebook links each domain to actual source examples and counterexamples with explicit exclusions.

## Blinding and validation status

**The analyst had already seen v1 contribution results. This amendment is post-exposure and exploratory.** Content-only packets provide no target, coefficient, contribution or error fields, but cannot restore investigator blindness. The new codebook, all 2,827 annotations, self-review and coverage-based figure plan were sealed before revised class summaries. Seal mapping digest: `7497046ac8871cb12465537ad776ca2eeb84c0fa4784065d2443a7705cdd4b74`.

Coverage is 1,763/2,827 (62.4%); 1,064 uncodable and 345 ambiguous propositions remain. The lower coverage than v1 is disclosed. Only 26 favorable and 15 adverse local polarity labels are assigned; unresolved is not neutral utility. Candidate participant parse rates are not role accuracy. All 449 speculative and the single contradictory proposition remain in the original predictive inputs and complete accounting.

No new independent thematic review or human validation was collected. Existing Sol/Luna agreement (1,097 features / 71 outcomes; support 58.5%, κ=.314) concerns prior epistemic judgments only, not the revised domains/frames/polarity. Reverse-order deterministic replay tests software consistency, not coding reliability. New thematic inter-rater agreement and construct validity remain unestimated. Do not describe this taxonomy as validated or portable.

A blank, result-masked packet covers 122 outcomes outside the initial discovery sample, with a separate key. Give an independent reviewer the **codebook and blank packet only** before showing them results. Some non-discovery text was used for lexical checks, so this is not an untouched confirmatory sample. The codebook specifies per-label agreement/prevalence, Jaccard, causal/negation confusion, epistemic κ and role/polarity checks. No human input or paid call was essential to this exploratory version. Independent review is still needed before strong thematic claims.

## Frozen prediction accounting and findings

The amendment reads saved contributions, not targets, embeddings or fitted models. All 5,654 sentence/model rows and native weights remain unchanged. Each of four separate ledgers—domain, domain × event, epistemic status and polarity—reconstructs all 360 predictions within 8.43e−14. Do not add the four ledgers together. Category-block intervals describe conditional class means and exclude systematic coding/utility-estimation uncertainty.

Knowledge/communication, social and ecological properties tend positive on average, and explicit uncertainty tends negative across more categories, with counterexamples. Broad finance effects are mixed; positive belief/identity associations retain a topical explanation. Information-enabling spans nine positive source categories, but many harm/role-specific cells are sparse. Adverse local effects are negative on average in seven V120 outcomes/four categories, with one category contrary; favorable effects have an interval spanning zero. No universal value rule follows.

All 1,224 class estimates, category signs, contrary examples, co-occurring-domain coverage and coverage-selected within-category contrasts are retained. Supported-only and unambiguous-member subtotals use actual denominators and original weights; they are not refitted or renormalized predictions. Figure E2 has editable SVG, PDF, PNG and a class key. The original Figure E, raw sentence examples, PCA scaling diagnostic, exact equations and all previous negative results remain unchanged in v1.

## Commands and preservation

From the repository root:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.taxonomy_amendment verify
.venv/bin/python -m feature_space_pilot.utility_validation.taxonomy_amendment report
.venv/bin/python -m pytest -q
```

The completed stages are `prepare`, `code`, `seal`, `analyze`, `report`, `verify`. Coding is closed after sealing. Do not rerun preparation/coding to change labels: create v3, preserve this mapping and disclose exposure. Reaggregation through `analyze` uses the existing seal and a fixed input contribution hash; it is not a new evaluation or utility-based selection step.

The original preservation manifest is unchanged. One inherited `.DS_Store` Finder metadata hash differs; its timing/cause are not established. The pinned exception records expected/observed hashes and permits **no scientific file** to change. Subsequent unpinned changes fail verification. Original living scratchpad/handoff bytes were snapshotted before their requested amendment. All other protected artifacts and code remain unchanged.

RED → GREEN tests cover missing implementation, scope/homonym regressions, opposite causal directions, negation, role/polarity separation, utility-field rejection, conservation, exposure disclosure, seal ordering/tampering and preservation exceptions. The final complete suite passed **519 tests** (25 amendment safeguards), with one existing undefined-correlation warning. The verification directory records test logs, delivery checks and artifact hashes.

Additional API cost: **$0**, no model refits, no new utilities/features/preferences, no change to V120 metrics or the hold recommendation, and no actual task-preference experiment. Do not use these exploratory classes to select a new predictive method or maximize R².
