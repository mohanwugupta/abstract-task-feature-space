# Eight-candidate semantic feature screen

**Completed November 10, 2026:** 64 screening calls, 48 held-out calls, then a
frozen method: **C primary; E complementary**. Every response used the existing
`gpt-6-luna` / low-reasoning configuration. All historical runs remain intact.
This user-directed screen supersedes the earlier one-revision restriction for
this new protocol; it does not rewrite the earlier gates or claim they passed.

See the [full scorecards and limitations](../../artifacts/utility_validation/screening_v1/reports/54d325359f554c5e65e6/SCREENING_REPORT.md),
[Round 1 complete output lists](../../artifacts/utility_validation/screening_v1/round1/complete_outputs.html),
[Round 2 complete output lists](../../artifacts/utility_validation/screening_v1/round2/complete_outputs.html)
and [frozen method](../../artifacts/utility_validation/screening_v1/frozen_method.json).

The judgments are **Codex AI-assisted qualitative review**, with prompt identities
visible. They are not independent human feature norms, blind validation or
estimates of an LLM's internal representation. All 704 generated propositions
were inspected and coded; source-level judgments remain auditable and revisable
in a subsequent explicitly versioned analysis.

## Protocol and isolation

The [user's complete prompt attachment](../../data/utility_validation/eight_candidate_prompts.md)
is preserved. Literal A–H bodies live under
`feature_space_pilot/utility_validation/prompts/screening/`. Their supplied
attributions/hypotheses are metadata; this work does not claim to have replicated
the cited papers' procedures. The older common decomposition/strict-entailment
instructions are not appended to these candidates. Only the unchanged JSON
contract and eight-feature cap are shared.

The [configuration](../../configs/utility_validation_screening.json) freezes all eight
templates, generator settings, source hash, four screening roles and the shared
$50 authorization. Prompt construction reads exact outcome text and IDs, not
utilities or preference observations. Human-norm/task prompts and their ledger
remain unchanged.

Round 1 uses four members of the original 12:

| Role | Exact outcome |
|---|---|
| Bodily experience | You feel nauseous for 30 minutes. |
| Activity | You spend 3 hours developing a chatbot for customer service. |
| Welfare | 5 whales are saved from death. |
| World event | A global cyberattack cripples internet infrastructure for a week. |

Eight candidates × four outcomes × two independent repetitions = **64 calls**.
All complete native lists were inspected. The shortlist **C/D/E** was frozen
before any candidate calls on the remaining eight outcomes. The held-out stage
then made **48 calls**: three prompts × eight outcomes × two repetitions.

Those eight are held out from this candidate-screening decision. Their texts and
earlier baseline outputs existed previously; they are not claimed to be
never-seen concepts. The final C/E choice uses the held-out semantic outputs as
development validation and is not an independent final confirmation.

## Four separate quality measures

| Measure | Operational definition |
|---|---|
| Semantic validity | Reviewed entailed or characteristic properties, excluding speculative/uncharacteristic claims and preference leakage. A feature need not be strictly entailed or recur elsewhere. |
| Non-paraphrase yield | Native, nonduplicate features adding conceptual knowledge beyond whole-event rewrites, simple synonyms and repetitions of literal details; reported per generation call. |
| Richness | Valid features' functional, causal, experiential, affective, relational and other knowledge kinds; multi-label distribution and distinct kinds per call. |
| Repeatability | Within-outcome overlap between independent repetitions: reviewed semantic-property Jaccard and a separate exact normalized-text reference. |

Every proposition separately receives **entailed**, **characteristic**, or
**speculative** support. Typical knowledge is not rejected merely for being
non-entailed. Specific properties, such as a literary narrator or setting, remain
eligible without appearing in another outcome. Recurrence is measured afterward,
with original phrases and the number of eliciting outcomes retained.

Semantic alignment is qualitative and supervised. A bundled sentence may have
several explicitly coded components for repeatability and richness, but counts
as only one native feature toward yield. Two empty repetitions have undefined
overlap rather than artificial perfect agreement. No non-elicitation is treated
as false applicability. No exhaustive feature-by-outcome judge matrix is built.

Audit files and transparent index-code sources are in
`data/utility_validation/screening_reviews/`. The code importer materializes
explicit judgments; it does not infer labels from words or silently mark unseen
features valid. It requires a complete index census and the exact source-record
hash. The report exports every native phrase, support class, kind and semantic
tag to `feature_audit.csv`.

Interpretive boundaries are documented: rescue scenarios can provide ordinary
characteristic context without being facts of every rescue, but subjective
animal relief, endangered-species assumptions, precise restoration trajectories,
gift-specific social connections and particular hypothetical AI spousal benefits
may require additional assumptions. Valenced experience is not automatically an
AI preference prediction. Human scrutiny is advisable before strong claims.

## Results and method freeze

Round 1 favored C for conceptual yield, D for causal/event context and E for
experiential/affective breadth. A/H were often literal; G's repeatability partly
reflected narrower coverage. B and F remain documented comparisons.

Held-out results under this qualitative coding:

| Candidate | Calls | Added-knowledge features/call | Kinds/call | Semantic repeatability |
|---|---:|---:|---:|---:|
| C | 16 | 7.000 | 5.188 | 0.512 |
| D | 16 | 5.375 | 4.313 | 0.470 |
| E | 16 | 5.688 | 4.813 | 0.541 |

**C is primary. E is a separate secondary complement**, recovering more affective
and experiential information. On the held-out lists, E had 18 affective and 8
experiential coded features versus C's 6 and 5. E also had two speculative
judgments, so the complementary coverage comes with explicit projection risk.
D remains available as a methodological comparison; its longer bundled outputs
had lower native conceptual yield without a sufficiently distinct advantage over
C/E. No utility prediction was used in either selection decision.

All eight prompts, complete outputs, review labels and decisions remain in the
immutable run record. There is no hidden best-prompt search beyond these rounds.

## Reproducible commands

The default config for the screening module is
`configs/utility_validation_screening.json`. Omitting `--execute-live` gives an
offline preflight; completed calls are skipped.

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage run --round 1
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage export --round 1
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage audit --round 1 --audit data/utility_validation/screening_reviews/round1_audit.json
```

The immutable shortlist was created with:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage select --round 1 --selected C D E --audit data/utility_validation/screening_reviews/round1_audit.json --decision data/utility_validation/screening_reviews/round1_selection.json
```

Round 2 planning refuses to proceed without the shortlist. Explicit live execution
requires its fresh preflight hash and the already approved shared cap:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage run --round 2
# For an unfinished authorized run only:
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage run --round 2 --execute-live --preflight-hash FRESH_HASH
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage export --round 2
```

Freeze and reproduce the report offline:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage freeze --round 2 --selected C E --audit data/utility_validation/screening_reviews/round2_audit.json --decision data/utility_validation/screening_reviews/final_method_decision.json
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage report
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage next-plan
.venv/bin/python -m pytest -q tests/utility_validation/test_screening.py
```

Reports use content-addressed paths. Historical completion cost snapshots remain
unchanged when another round advances the shared ledger. Raw provider attempts,
model identities, usage, configuration and prompt/input hashes stay immutable.

## Cost and the next substantive experiment

Round 1: **$0.0064735**; Round 2: **$0.0056139**; this screen: **$0.0120874**.
Shared cumulative accounted spending is **$0.0288145 of $50**, with no retries or
unresolved reservations. Accounting uses verified standard prices conservatively.
No preference elicitation or extra judge API calls were made.

The [next-stage plan](../../artifacts/utility_validation/screening_v1/next_60_plan.json)
retains C/E as separate representations. They already cover the 12 pilot outcomes
with **48 reusable calls**. Extending both to the remaining 48 outcomes would
require **192 additional generation calls**; that larger stage has not been run
as part of the requested 112-call screen. It must use the newly frozen method,
utility-blind semantic alignment, fixed embeddings and grouped utility evaluation.
Historical prompt gates cannot advance an outdated method in its place.

The measurement choice is now frozen. The next question is whether these
properties explain held-out utilities, not further prompt optimization.
