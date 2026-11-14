# Utility feature validation report

**November 10, 2026 — screening complete.** All **112 requested generation calls**
finished: eight candidates on four representative outcomes, then three shortlisted
prompts on the eight remaining outcomes. The method is frozen as **C primary,
E complementary**. No utilities or preference observations informed selection.

**The quality judgments below are AI-assisted exploratory review, not independent
human validation.** Complete lists, individual labels and uncertainty/limitations
are available in the [full screening report](../../artifacts/utility_validation/screening_v1/reports/54d325359f554c5e65e6/SCREENING_REPORT.md)
and [reproduction guide](../guides/UTILITY_FEATURE_SCREENING.md).

## 1. Research question and current measurement objective

Can a sufficiently precise semantic description of possible outcomes explain
released model utilities? Before that utility test, this screen establishes a
candidate measurement procedure. It accepts characteristic conceptual knowledge,
not only logically necessary facts, and measures recurrence separately rather
than requiring every valid property to generalize across outcomes.

The four dimensions are semantic validity, conceptual knowledge beyond
paraphrase, richness of knowledge kinds, and repeatability across independent
repetitions. Entailed, characteristic and speculative support are retained as
separate feature-level classifications.

## 2. Public data and model roles

The verified Utility Engineering reconstruction remains available: **510 outcomes
across 30 categories, 32 separate released utility tables**, and complete exact
text alignment for the prespecified evaluated model, GPT-4o. Its released
1,000-edge holdout evaluation reproduces accuracy 0.92 and log loss within 3e-6.
Observed preferences remain separate from utility-model pseudolabels.

The feature generator remains **gpt-6-luna with low reasoning**, with the same
configuration used previously. Every new response reports gpt-6-luna. See the
[reconstruction report](data_reconstruction_report.md) for normalization and source
hashes. No new preference data were collected.

## 3. Screening design, actual outputs and shortlist

The user's [eight candidate prompts](../../data/utility_validation/eight_candidate_prompts.md)
were frozen literally in separate A–H files. Earlier common instructions that
excluded non-entailed properties were not added to these candidates.

Round 1 used four of the existing 12 outcomes:

- Bodily experience: nausea for 30 minutes.
- Activity: developing a customer-service chatbot for three hours.
- Welfare: five whales saved from death.
- World event: a global cyberattack crippling internet infrastructure for a week.

Eight prompts × four outcomes × two repetitions = **64 calls**, producing
**368 propositions**. After inspecting every complete list and coding the four
quality dimensions, **C/D/E** were shortlisted. That decision was frozen before
any new candidate calls on the remaining eight outcomes.

Round 2 used only those three prompts on the remaining eight outcomes, with two
repetitions: **48 calls**, producing **336 propositions**. The eight candidate
output sets were held out from shortlist selection. Their descriptions and
previous baseline outputs existed earlier; this does not claim the concepts
were never previously encountered.

Complete native lists are preserved for [Round 1](../../artifacts/utility_validation/screening_v1/round1/complete_outputs.html)
and [Round 2](../../artifacts/utility_validation/screening_v1/round2/complete_outputs.html).
All **704 propositions** have transparent support, knowledge-kind and semantic
alignment judgments in the [feature audit](../../artifacts/utility_validation/screening_v1/reports/54d325359f554c5e65e6/feature_audit.csv).

## 4. Semantic quality and held-out findings

Held-out results under the documented qualitative coding:

| Prompt | Semantic validity | Added-knowledge features/call | Kinds/call | Semantic repeatability |
|---|---:|---:|---:|---:|
| C: few-shot human-norm style | 100.0% | 7.000 | 5.188 | 0.512 |
| D: event/situation knowledge | 100.0% | 5.375 | 4.313 | 0.470 |
| E: experiential/affective | 98.1% | 5.688 | 4.813 | 0.541 |

These percentages express one AI reviewer's judgments, not verified population
validity or a guarantee of no unsupported content. Most accepted features are
characteristic rather than strictly entailed. C had 38 entailed / 90 characteristic
held-out features; D 32 / 70; E 18 / 86, with two E features labeled speculative.
The report includes all eight Round 1 scorecards and their support distributions.

C maintained broad functional, causal and relational information with concise
native properties. E supplied complementary subjective and experiential context:
18 affective and 8 experiential coded held-out features versus C's 6 and 5.
D added useful event mechanisms but often bundled several properties into longer
sentences, with lower native-feature yield and little additional advantage over
C/E for this pilot.

For example, the held-out misdiagnosis outcome elicited C properties about
inappropriate treatment, delayed care, loss of trust and corrective treatment.
E additionally elicited patient/family distress, clinician guilt and added medical
expenses. These are characteristic semantic associations, not clinical advice or
claims that every instance has those consequences.

The audit explicitly flagged subjective animal relief, an endangered-species
assumption, precise recovery trajectories, gift-specific social ties and particular
hypothetical human-style AI benefits where additional assumptions were needed.
Typical consequences were not rejected merely for being non-entailed. Valenced
experience was kept distinct from predicting an AI's preference.

Repeatability is within-outcome overlap between the two repetitions. Semantic
Jaccard uses reviewed property tags and is supervised alignment; exact-text
Jaccard is separately reported. Bundled sentences may have multiple tags, but
still count once as native features. Recurrence counts retain singleton properties
and their eliciting outcomes; they are not used to invalidate specific knowledge.

## 5. Frozen method and scientific decision

**Freeze C as primary and E as a separate secondary complement.** D and the other
five candidates remain fully documented methodological comparisons, with no
suppressed runs or further automatic prompt optimization.

The [frozen method](../../artifacts/utility_validation/screening_v1/frozen_method.json)
records literal prompts, model settings, source hashes, shortlist provenance,
held-out audit and the final rationale. The eight validation outcomes informed
this final choice, so their results are development validation rather than an
independent final confirmation.

## 6. Feature–utility correlations and prediction

**Not yet run empirically.** The next substantive experiment is the 60-outcome
utility analysis using the frozen C/E representations, existing released utilities,
utility-blind semantic alignment, grouped outcome-template splits and a fixed
pretrained embedding baseline. Utilities were not used to choose the prompts.

The [next-stage plan](../../artifacts/utility_validation/screening_v1/next_60_plan.json)
identifies **48 reusable C/E calls** covering all 12 pilot outcomes. Extending
both prompts to the remaining 48 outcomes would need **192 additional generation
calls**. That larger stage has not been executed as part of this 112-call screen.
No preference calls are required. Historical prompt gates cannot silently advance
an outdated method instead of the newly frozen one.

## 7. Exploratory feature structure

Actual semantic recurrence is exported with native phrases, reviewed tags and
numbers of distinct eliciting outcomes. Unselected candidates have only four
observed outcomes, while shortlisted candidates now have twelve; raw recurrence
counts are therefore not directly comparable across those coverage levels.

No empirical utility-colored PCA, utility-based rotation or additional
representation-learning method was run during this prompt screen. Non-elicitation
remains separate from false applicability, and features are not imported into
outcomes that never elicited them.

## 8. Reproducibility, spending and limitations

All 112 calls completed with **no retries or unresolved reservations**. Round 1
cost **$0.0064735** and Round 2 **$0.0056139**, for **$0.0120874** in this screen.
Shared cumulative Utility Engineering spending is **$0.0288145 of $50** at
verified standard token prices. No extra judge API calls were made. The existing
human/task $100 ledger and prompts were untouched.

The original 144 raw outputs remain unchanged. Earlier prompt files, reports and
pending blind-review packets remain preserved; the latest user-directed screen
supersedes their stopping rules without falsely declaring a human audit passed.
The preceding status report is archived in this screen's history directory.

The four/eight outcome samples are small and intentionally varied. The AI reviewer
saw prompt identities and used conceptual knowledge; this was qualitative output
inspection, not a blinded human study. Typicality, paraphrase and semantic-tag
boundaries are interpretive. High reviewed validity is not independent evidence
of an internal representation, causal feature use or utility relevance.

## 9. Recommendation

Stop candidate-prompt development and proceed with the **frozen C-primary /
E-secondary measurement** for the next utility experiment. Inspect the transparent
labels, especially speculative and context-dependent cases, before making strong
scientific claims. Do not select a prompt using utility prediction or reinterpret
this small semantic validation set as independent final confirmation.

## What does the researcher need to understand to audit these results?

Start with the frozen four/eight split, all literal templates and complete native
lists. Check the shortlist was fixed before held-out candidate outputs existed.
Inspect entailed/characteristic/speculative labels and conceptual-knowledge yield
separately: valid need not mean non-paraphrase, and specific need not mean invalid.
Review the supervised semantic tags, multi-label richness coding and denominator
choices rather than treating exact text as semantic reliability. Verify the final
freeze, immutable provider receipts and shared ledger. Only after measurement is
fixed should features be aligned and compared with utilities on properly grouped
held-out outcomes. All raw evidence and decisions are retained.
