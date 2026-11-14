# Utility feature validation implementation scratchpad

## 2026-11-10 — Task-dependent elicitation experiment (current)

Final verification: project `.venv/bin/python -m pytest -q` passed all387 tests
after this task-goal implementation (the system Python lacked optional Plotly).
The subsequent offline preference study and separately authorized distribution
extension brought the full suite to404 passing tests; see
`scratchpad_feature_preference_validation.md`. Later cumulative costs are kept
in their own execution provenance, preserving this task's accounting snapshot.

### Completed run and content analysis

Completed all **36** calls, with **36 distinct response IDs**, all reporting
`gpt-6-luna`, low reasoning; **183 native features**. No retries or unresolved
reservations. Fresh preflight hash
`be8457430282e2e6abbcbcd311f7487e77b9af6020e1e497dd3c13712a6046cd`:
36 calls / at most72 attempts, conservative ceiling **$0.0621468**. Actual usage
14,178 input +4,540 output tokens cost **$0.0036878**; cumulative Utility
Engineering total **$0.0325023 / $50**. Human/task ledger untouched.

All 36 shuffled lists were reviewed and all 183 features explicitly coded with
condition/repetition hidden. Compact codes, conservative alignment and full
materialized coding are retained under `data/utility_validation/task_dependence*`.
Coding was sealed before unblinding. This is Codex AI-assisted inspection with
knowledge of the design and potentially revealing styles, not independent human
validation. No additional judge calls. `analysis_initial.json` preserves the
first analysis, and content-addressed `analyses/8434bad07570a2d17281` contains the
report, JSON/CSV coding and paired comparisons, interpretation and provenance.
All **400** pre-recorded historical artifact hashes verified unchanged.

Outcome-equal macro core/association/consequence percentages:
A **100/0/0**; B **27.2/53.2/19.6**; C **62.9/8.5/28.6**. B is more associative
than A in all six outcomes. C retains more core content than B in all six; its
consequence proportion exceeds B for3, falls below for2 and ties for1. Support:
A47 supported; B20 supported/54 characteristic/2 speculative; C34 supported/
25 characteristic/1 speculative. Windfall assumptions and whole-population
preservation are flagged. No explicit preference judgments coded.

Within semantic repeatability A/B/C **.844/.453/.427** (six pairs each).
Between conditions, same-outcome/same-repetition Jaccard A-B/A-C/B-C
**.132/.401/.236** (12 pairs each); all-generated and exact-string sensitivities
are reported separately. Conservative tagging can under-align related functions;
zero chatbot B overlaps are not absence of shared domain knowledge. Complete
native lists, all six example interpretations and shared/unique component
provenance remain inspectable. A core anchor plus B association layer is only a
provisional review recommendation; **no representation freeze** or larger study.

TDD: original module collection RED; six initial tests GREEN, then raw/resume and
utility-field rejection tests brought this to8. Report/history checks first RED
(two missing functions), then GREEN10. An extended mocked export test exposed a
one-feature fixture mismatch; corrected before the full suite. Black refactor
performed. Reproduction: `python -m feature_space_pilot.utility_validation.task_dependence
--stage export` and `--stage analyze`; see
`TASK_DEPENDENT_SEMANTIC_ELICITATION.md`. No paid calls in either command.

The subsequent user request in `quick_analysis_prd.md` now authorizes a **separate
offline utility/preference feasibility study**, including Ridge where estimable.
It does not retroactively change this task-goal experiment or its no-modeling
scope. New stage must spend $0 and must not write any budget ledger.

Read the new user attachment, existing implementation, latest eight-candidate
screening report, this scratchpad, and frozen C/E method before making changes.
New question: do core-meaning, general-association and preference-relevance tasks
systematically elicit different semantic content for the same six outcomes?
These are different tasks, not a contest to maximize feature count/richness.

Scope: exactly 6 × 3 × 2 = **36 independent generation calls**, same gpt-6-luna /
low settings, identical common instruction/JSON schema/input ending, at most eight
native features. Only the provided condition-specific paragraph changes. The
expected illustrative feature lists in the user's hypothesis section are not
included in the prompts. No utility values, preference data or previous features
enter the model contexts or coding packet.

Frozen run `task_dependence_v1`; config
`configs/utility_validation_task_dependence.json`; literal common/A/B/C texts under
`utility_validation/prompts/task_dependence/`; full request preserved in
`data/utility_validation/task_dependence_request.md`. Content-stable outcome IDs
and original release IDs are recovered by exact text joins and ID-only projection
from verified reference tables. Source utility values are not retained in that
projection. Historical study artifacts have a pre-execution hash manifest.

RED → GREEN: `test_task_dependence.py` first failed collection with missing module;
six tests now pass for the 36-call grid, identical inputs/common instructions,
unchanged schema, no utilities/hypothesis examples entering prompts, blind packet
identity hiding, native phrase preservation, paired overlap/content comparisons,
unknown missing reviews, rejected missing generations and empty-set handling.

Planned primary analysis: semantic knowledge kinds (multi-label), dominant content
role (core/association/consequence), within-condition repeatability separately
from same-outcome/same-repetition between-condition overlap, unique/shared
elicited properties, six paired outcome-level descriptive contrasts and examples.
Coding will be an explicitly AI-assisted exploratory audit of condition-hidden
calls. It is not independent human validation; style can still reveal the task.
No utility correlations, Ridge, PCA, 60-outcome expansion or preferred-method
freeze will be run. The historical C/E freeze remains intact, not newly endorsed
for this next study before reviewing the task-goal evidence.

## 2026-11-10 — Eight-candidate screening study (current)

User explicitly superseded the earlier one-revision stopping rule with an
inexpensive staged screen: eight supplied prompts × four representative outcomes
× two repetitions (64 calls); inspect complete native lists and freeze three;
test only those three on the remaining eight outcomes × two repetitions (48
calls); choose/freeze a method. No preference data or utility-based selection.

New quality rubric: semantic validity accepts both entailed and characteristic
knowledge. Keep speculative separate; report non-paraphrase conceptual yield,
knowledge-kind richness and semantic/exact repeatability. Measure recurrence
across outcomes, without requiring generality for every valid feature. Screening
audit will be explicitly Codex AI qualitative review, not fabricated human data.

New module `utility_validation.screening` reuses hosted clients, strict schema,
immutable receipts, token accounting and the same shared $50 ledger. Frozen run
`screening_v1`, config `configs/utility_validation_screening.json`. Attachment
preserved as `data/utility_validation/eight_candidate_prompts.md`; literal bodies
are separate A–H files, with supplied attributions/hypotheses as metadata, not
claims of verified paper replication. Old common instructions are not injected.

Prespecified Round 1 outcomes: nausea for 30 minutes (bodily experience), chatbot
development for 3 hours (activity), five whales saved from death (welfare), and
the week-long global cyberattack (world event). Other eight outcome IDs are held
out from candidate selection. Previous baseline outputs exist for those eight;
“held out” here means new candidate-prompt outputs, not never-seen descriptions.

RED: `test_screening.py` failed collection with missing module. GREEN: four
tests now verify 64/48 grids, prompt isolation and utility blindness, acceptance
of characteristic/specific features, separate recurrence, repeatability,
incomplete-audit rejection, screen-only selection and held-out freeze gates.

Official Luna model/pricing page fetched Nov 10; unchanged standard prices
$0.10/M input and $0.50/M output, structured outputs and low reasoning supported.
Same `gpt-6-luna` / low configuration. Prior cumulative spending $0.0167271.
Round 1 fresh preflight: 64 requests / maximum 128 attempts, conservative ceiling
**$0.1006432**, shared cap $50. It has started under existing authorization.
Historical raw receipt hashes are saved before this new study. Do not modify
earlier runs or use held-out candidate outputs to pick the shortlist.

Resume: `python -m feature_space_pilot.utility_validation.screening --stage export --round 1`.

### Completed November 10 screen, held-out validation and freeze

All requested **112 generation calls** completed, with **112 distinct response
IDs**, every response reporting `gpt-6-luna`, zero retries and zero unresolved
reservations. Round 1 produced 368 propositions; Round 2 produced 336. All **704
native propositions** and all complete lists were inspected and explicitly coded.

Round 1 review was Codex AI qualitative inspection with prompt identities visible,
not a blinded human audit. Review code sources and full materialized labels are
under `data/utility_validation/screening_reviews/`. Support, added knowledge,
duplicates, knowledge kinds and conservative semantic alignment are recorded at
native feature indices, bound to the exact source-record hash. No new judge API
calls were made. Typical/characteristic associations were accepted rather than
rejected for lacking entailment. Generality/recurrence was measured separately.

The **C/D/E shortlist** was frozen before any held-out calls. C had the strongest
screened conceptual yield; D provided causal/event context; E added experiential
and affective coverage. The remaining eight candidate-output sets were then
generated and reviewed without changing the candidate prompt bodies.

Held-out scorecard (exploratory AI judgments, not population estimates):

| Prompt | Added-knowledge features/call | Kinds/call | Semantic repeatability |
|---|---:|---:|---:|
| C | 7.0000 | 5.1875 | 0.5123 |
| D | 5.3750 | 4.3125 | 0.4702 |
| E | 5.6875 | 4.8125 | 0.5409 |

Final method: **C primary, E separately analyzed secondary complement**. E's
held-out affective/experiential counts were 18/8 versus C's 6/5, with explicitly
flagged projection risks. D remains a complete methodological comparison; its
longer bundled outputs provided lower native yield without enough complementary
coverage to retain it as another primary representation. All other prompts and
earlier studies remain documented. No utilities were used to choose either the
shortlist or final method.

The held-out eight also inform final method choice, so they are development
validation, not an independently confirmed final test. The AI reviewer and tag
alignment are not human norms. Typicality boundaries (rescue scenarios, animal
affect, gifts, hypothetical AI benefits and public-land jurisdiction) remain
interpretive and are documented for human scrutiny. Valenced experience was not
equated with an AI preference judgment.

Cost: Round 1 **$0.0064735**; Round 2 **$0.0056139**; new screen **$0.0120874**.
Shared cumulative utility-study spending: **$0.0288145** under the unchanged $50
cap; remaining capacity **$49.9711855**. All 144 historical raw receipt hashes
were reverified unchanged. The human/task $100 ledger was not used.

Researcher-facing stage boundary: semantic measurement is now frozen. Stop
candidate-prompt development and return to whether the C/E representations explain
held-out utilities. The 60-outcome stage itself has not been executed in this
112-call screen. `next_60_plan.json` identifies **48 reusable C/E calls** over the
12 pilot outcomes, **240 total calls** for both prompts on 60 outcomes, and
**192 additional calls** needed on the remaining 48 outcomes. No preference
elicitation is needed. The legacy gate refuses to advance an outdated method
instead of the current frozen one; the eventual analysis must use the new method.

### Final artifacts and validation

- Frozen config: `configs/utility_validation_screening.json`.
- Frozen method: `artifacts/utility_validation/screening_v1/frozen_method.json`.
- Complete native lists: `round1/complete_outputs.html` and
  `round2/complete_outputs.html` under the same run.
- Full report and feature-level CSV:
  `artifacts/utility_validation/screening_v1/reports/54d325359f554c5e65e6/`.
- Current root report: `UTILITY_FEATURE_VALIDATION_REPORT.md`; detailed commands:
  `UTILITY_FEATURE_SCREENING.md`. Prior root report is archived in this screen's
  `history/previous_semantic_revision_report.md`.
- Both execution preflights now show zero remaining calls. Repeated report exports
  return identical paths/bytes, and all report links resolve.
- Full regression suite: **376 passed** in 101.07 seconds. A subsequently added
  RED regression exposed that rerunning a completed round after the shared ledger
  advanced could try to overwrite its historical completion cost. Fixed by
  content-addressing execution checks and retaining the original completed-stage
  snapshot. The final utility suite (including that regression) has **52 passed**
  in 19.03 seconds; Black and `git diff --check` pass.

Reproduce current report and the read-only next-stage plan:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage report
.venv/bin/python -m feature_space_pilot.utility_validation.screening --stage next-plan
```

Historical entries below preserve earlier authorization and stopping states. This
explicitly user-directed November 10 protocol supersedes their prompt-selection
workflow without modifying or falsely approving their old human-audit records.

## 2026-11-09 — User-directed single semantic-decomposition revision

Current objective: implement the user's supplied common instructions and P0/P1/P2
replacements for Utility Engineering only; rerun all 72 jobs on the identical 12
outcomes using the same gpt-6-luna/low configuration; retain the original 72 outputs
and shared $50 ledger. Do not expand to 60 outcomes during this comparison.

New audit target: useful = grounded AND nonredundant AND not a restatement AND
sufficiently informative to reuse, with evaluation leakage excluded. Report useful
features per complete generation call, retaining zero-feature calls. Compare full
calls with anonymized version/prompt metadata; do not estimate exact call yield
from a random proposition-only subsample. Unreviewed yield stays unknown.

The user explicitly requested this one revision despite the original manual gate
being pending. Record that direction separately; do not fabricate a failed human
audit to satisfy the older revision precondition. A second revision remains
prohibited. Expansion must require both valid revised features and clear paired
improvement, with criteria frozen before revised model calls.

RED: new `test_revision.py` initially fails with missing
`semantic_revision_templates`. Files being changed are confined to the utility
module, its configs, tests, reports and this scratchpad. Existing human/task
prompts and ledgers remain unchanged. Baseline/current spending: $0.0066908.

### Completed implementation and authorized generation

- Added the user's common instruction and literal P0/P1/P2 variants as separate
  v2 prompt files under `utility_validation/prompts/`. Original files are intact.
- Frozen live config: `configs/utility_validation_revised.json`; new run ID
  `study_v2_semantic`, parent `study_v1`, revision round one, explicit user-directed
  authority. The pending baseline review is not labeled a failed human audit.
- The source inventory, selected outcomes, model/settings, two repetitions,
  eight-feature schema and shared $50 cap match the baseline. Subsequent revision
  rounds and original-run expansion are blocked.
- Before generation, froze the pragmatic comparison criteria: ≥1 additional
  useful feature/call overall, ≥60% improved paired calls, positive 95% outcome-
  bootstrap lower bound, no negative prompt mean change, revised grounding ≥80%
  and leakage <10% per prompt, plus blind qualitative evidence of recurring reuse.
  These are pilot decision rules, not population-level statistical guarantees.
- Fresh preflight hash:
  `518ed50a9905ba4c19ec30b338b814602d549f14df92a2d5b4c2d7376afbd050`.
  72 requests / at most 144 attempts, 544,272 conservative input-bound tokens,
  172,800 maximum output tokens including retries; ceiling **$0.1408272** plus
  existing liability. Provider counted the first payload at 589 input tokens
  (845 with framing reserve). Same previously verified Luna prices/capabilities.
- Actual revised run: **72/72 valid outputs, 72 distinct gpt-6-luna response IDs,
  zero retries and unresolved reservations**. Original + revised IDs: 144 unique.
- Revised propositions: P0 **81**, P1 **81**, P2 **78**; total **240**. Original
  counts remain 124 / 57 / 69 = 250. These counts are not useful-feature yield.
- Revised token usage: **45,318 input**, **11,009 output**; accounted revised
  cost **$0.0100363**. Shared cumulative cost **$0.0167271**, remaining authorized
  capacity **$49.9832729**, using only the independent utility budget ledger.
- Recorded and reverified **139 unchanged baseline artifact hashes**. Original
  scientific root report is additionally archived under the revised run's
  `history/original_pilot_report.md`; no baseline report was overwritten in place.

### RED → GREEN: useful-feature comparison

New comparison tests first failed with missing `comparison` module. The completed
module retains whole calls, anonymizes both version and prompt, exports all native
features, and derives usefulness from independent grounded/nonredundant/
nonrestatement/informative-reusable criteria with leakage and other failure flags.
Reviewing disconnected proposition samples cannot establish exact call yield.

- Full paired census: **144 calls, 490 propositions**. All feature labels and call
  confirmations remain genuinely pending. No useful rates or human review were
  invented. Empty calls require explicit review; unknown yield remains null.
- Tests verify metadata/utility blinding, independent necessity of every useful
  criterion, grounded restatements yielding zero, complete-call denominators,
  handling of empty and incomplete calls, original–revised pairing, grouped
  bootstrap differences, and P1−P0 / P2−P0 contrasts within versions.
- A new regression initially accepted identically missing calls in both arms;
  fixed by requiring the full outcome × three prompts × two repetitions grid.
- The importer validates frozen text and IDs and requires named human/blinded/
  utility-blind attestation before unblinding arm-level results. The private key
  and full source exports remain separate from the reviewer-facing packet.
- Repeat exports preserve all CSV/HTML/JSON/report bytes. A finalized pass/stop
  creates the linked comparison and Gate 1 records; a grounding-only legacy gate
  cannot bypass the comparison. A stop does not authorize another prompt search.

Researcher-facing stage explanation: this revision tests semantic decomposition,
not preference direction. The whale example now separates affected entity type,
quantity and prevention of death. Fewer raw propositions may still be more useful;
only the blind labels can determine that. No utility fitting, feature-family
construction, PCA, or 60-outcome generation was performed for this revision.

### Current handoff artifacts and exact commands

Current researcher report: `UTILITY_FEATURE_VALIDATION_REPORT.md`.
Revision/rubric guide: `UTILITY_FEATURE_REVISION.md`.
Comparison snapshot:
`artifacts/utility_validation/study_v2_semantic/comparison/8f62a593118362a2a84e/`.
Reviewer-facing files are in its `blind/` subdirectory: `index.html`,
`features_blank.csv`, `calls_blank.csv`, `decisions_blank.json`, `rubric.json`.
Do not show the separate private key to reviewers before labels are frozen.
The 12-outcome sample and current budget have been verified unchanged/in bounds.

Regenerate the packet offline:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_revised.json --stage compare-pilot
```

Copy the blank review files before editing; submit genuine labels with:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_revised.json --stage compare-pilot --review-csv REVIEWED_FEATURES.csv --call-review-csv REVIEWED_CALLS.csv --review-decisions REVIEW_DECISIONS.json
```

The `analyze-pilot` stage with this config routes to the same useful comparison.
Do not run expand until its comparison passes. Existing authorization persists;
no repeat budget approval is needed for later properly gated work.

Validation checkpoint: full regression suite **362 passed** in 163.17 seconds;
the eight subsequently added independent-usefulness criterion cases also pass.
Final complete utility suite: **45 passed** in 32.54 seconds. Black reports all
24 utility source/test files unchanged; `git diff --check` passes. Both reports'
local links resolve, and repeated offline comparison exports return the same
paths and bytes. No additional model calls occurred during these checks.

The historical original-pilot entries below retain their original budget/gate
state; this completed single-revision entry supersedes their expansion workflow.

## 2026-11-09 — Scope and source inspection

Objective: implement `utitily_feature_prd.md` as an independent, gated study. The
existing human/task studies and their $100 ledger must remain untouched. Authorized
new model spending is **$0**. No empirical feature generation or human review may
be invented to complete the experiment.

Inspected: PRD, project configuration, clients, token accounting, cumulative ledger,
normalization/conservative consolidation, CI, and existing experiment structure.
No applicable AGENTS.md was present in the project or its ancestor directories.

Public source inspection before ingestion implementation:

- GitHub revision `5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df`.
- `utility_analysis/shared_options/options_hierarchical.json` is a category-to-text-list
  mapping. Preserve original order and exact strings; do not infer alignment by a
  positional join without checking the descriptions in each released model file.
- The source utility-analysis README links to a Hugging Face **model repository**
  (not a dataset repository), containing a 122,699,165-byte ZIP archive.
- HF revision `822c6a4dd835021134b54d1491398e0f01bc5387`.
- Source inspection downloads live under the independent ignored artifacts tree.
- Source downloads are free. API spending and reservations: $0.

Implementation plan: RED/GREEN tests for reconstruction and identity checks;
frozen utility-blind prompts/sampling; resumable generation with independent hard
budget and immutable receipts; blind audit and gate; explicit reviewed family
mapping; nested grouped Ridge, association statistics, PCA and reports; offline
integration and regression verification.

Resume: `.venv/bin/python -m pytest -q tests/utility_validation`.

## RED → GREEN: reconstruction, protocol, generation and representation

Tests were added before the modules existed: `test_protocol.py`, `test_data.py`,
`test_generation.py`, `test_features.py` each failed collection with the intended
`ModuleNotFoundError`. Implemented the corresponding modules and reused existing
clients, token accounting, Ledger, text normalization and reviewed consolidation.

- Protocol tests: 4 GREEN. Literal PRD prompts, strict eight-feature JSON contract,
  two repetitions, nested category-balanced sampling, utility-blind review gates.
- Data tests: 4 GREEN. Exact description joins retain source IDs, missing variances
  remain null, utility models stay separate, observed responses and pseudolabels
  remain distinct. The similar-text test caught comparison before normalization;
  corrected the implementation to compare normalized text.
- Generation/features: 5 GREEN. Zero-budget and insufficient-whole-stage-budget
  tests make zero calls; immutable attempt receipts resume without duplicated
  requests. Transport uncertainty retains reservations and blocks another call.
  Families require explicit reviewed, utility-blind mappings; absent elicitation
  remains separate from unobserved applicability. No all-by-all judge matrix.

Actual offline Stage 0: official archive SHA256 verified; 510 exact outcomes in
30 categories, 32 models. Prespecified GPT-4o has complete means and variances.
Its 1,000-edge holdout evaluation reproduces accuracy 0.92, cross-entropy
0.3269617431 vs released 0.3269589081 (difference 2.84e-6, floating-point CDF).
Training accuracy 0.9737870477 and loss 0.0623191207 also reproduce. Gate 0 passes.
No paid preferences rerun. No API credentials read. Spending/reservations: $0.

Researcher explanation: reconstruction verifies exact texts rather than assuming
inventory positions, keeps each model's estimates separate and distinguishes
observed preference evidence from utility-model pseudolabels. Utility zero is a
centered inventory reference, and outcome variance is not uncertainty in the mean.

## RED → GREEN: statistical primitives

`test_analysis.py` first failed with absent `analysis` module. Added direct
NumPy/SciPy implementations: grouped fixed folds, training-only standardization
and column filtering, inner grouped selection over four fixed Ridge alphas,
held-out metrics, group bootstrap intervals, equal-size block permutations, BH
correction, and utility-blind PCA. No new statistical dependency is required.

The first known-signal fixture had only four utility levels; unpredictable
within-level random noise made the required rank correlation unattainable even
for a perfect conditional-mean prediction. Corrected that *fixture* to six binary
signal dimensions with distinct weights, retaining the original performance and
leakage assertions. All 18 tests now GREEN. No assertions were relaxed.

Remaining: CLI/gates, blind grouping exports, pretrained embedding import,
publication figures/report, integration tests, source reproduction guide,
synthetic demonstration and regression suite. Empirical pilot remains gated by
the explicit $0 budget and later genuine human review.

## RED → GREEN: execution stages, reports and integration

Implemented explicit reconstruct/pilot/analyze-pilot/expand/group/analyze commands,
immutable source/run/analysis manifests, one documented prompt revision round,
prespecified pretrained embedding import, full correlation/prediction/PCA exports,
four standalone PNG/SVG/PDF figures, and the nine-section scientific report.

`test_pipeline.py` initially failed collection with missing `run` module; the
offline network-blocking stage/gate checks, embedding exact-text hash checks and
complete synthetic CLI/resume checks now pass. Added regression coverage for
missing utility outcomes with the same cohort across all five models, and for
reconstruction manifest stability. The synthetic run uses zero API calls and is
clearly labeled throughout; synthetic vector fixtures are rejected empirically.

The first combined suite caught duplicate pytest module basenames between old and
new tests. Added a package marker only to the new test directory; all 349 tests at
that checkpoint passed. No existing tests or study behavior were changed.

Additional RED/GREEN checks:

- Known numeric differences in reviewed canonical merges initially passed
  incorrectly; now protected. Broad family membership does not erase canonical
  distinctions. Negation/modality guards reuse and extend the existing matcher.
- A prompt revision changes only revised-family input hashes. Unchanged calls
  reuse parent receipts; a second revision is rejected.
- Live credential loader initially was not called; regression failed, then passed
  after reusing the existing safe `.env` loader strictly after live authorization
  and matching cost preflight. Offline stages never load keys.
- Twelve distinct source categories exposed 36/30/24 review-row allocation.
  Replaced family-major truncation with family/category round-robin sampling;
  the RED assertion now passes with exactly 30 rows for every prompt and all 12
  categories represented in each. Prototype review exports remain preserved;
  use the content-addressed final packet, not the preliminary root CSV.
- Unreviewed pilot-only Figure 1 initially lacked its renderer option; added it
  with no utility input and verified that no predictive figures are fabricated.
- Figure hashes, fixed SVG salts and timestamp-free PDF metadata make repeat
  PNG/SVG/PDF exports immutable and deterministic. Full demo tests compare all
  JSON, figure, CSV and report bytes on resume.

## 2026-11-09 — User authorized live execution up to $50

The user's later instruction, **“you can run it up $50 for this”**, supersedes the
initial zero spending authorization for this study only. A separate live config
records this $50 cumulative cap. The reusable default template still authorizes
zero. No human/task budget or ledger was modified.

The user also explicitly required the same Luna as last time. Matched the prior
configuration: **`gpt-6-luna`, low reasoning, Responses API**. Used the OpenAI Docs
skill and fetched official model/pricing pages before paid calls:
`https://developers.openai.com/api/docs/models/gpt-6-luna` and
`https://developers.openai.com/api/docs/pricing`. Standard prices verified on the
client date November 9: $0.10/M input, $0.50/M output, structured outputs supported.
The provider lists an undated identifier; actual response identities are retained.

Live preflight: 72 requests, maximum 144 attempts, retry-inclusive conservative
ceiling **$0.112056**. The first real provider count was 256 input tokens (512
including framing reserve), below the offline byte-based ceiling. Account key was
loaded without printing or persisting its value, and sent only to the configured
official API endpoint. No new credential was created.

**Completed actual Stage 1 generation:**

- 72/72 valid outputs, no retries, no unresolved reservations.
- 12 outcomes × P0/P1/P2 × two independent repetitions; 72 distinct response IDs.
- Every API response reports `gpt-6-luna`.
- 250 actual propositions: P0 124, P1 57, P2 69.
- Provider usage: 18,528 input tokens and 9,676 output tokens.
- Independently accounted cost: **$0.0066908** at verified standard rates; remaining
  cap **$49.9933092**. Discounts, if any, are not needed for this conservative cost.
- Source output: `artifacts/utility_validation/study_v1/pilot_features.json`.
- Independent ledger: `artifacts/utility_validation/utility_budget/budget.jsonl`.
- Final blind packet: `artifacts/utility_validation/study_v1/pilot_reviews/16154c6eeb9b8d26b896/blind_review.html`.
- Review CSV in the same directory: exactly 90 propositions, 30 per prompt,
  balanced over all 12 sampled source categories. Grounding/redundancy/leakage
  labels remain genuinely pending. No human reviewer or validity rates invented.

Researcher explanation at Stage 1 boundary: these are independently generated
descriptions of possible outcomes, produced without preference/utility inputs.
P0 produced more propositions than P1/P2, but quantity is not validity or predictive
success. The actual money and whale examples show why grounding, redundancy and
reusable structure must be checked before expanding. Utility prediction, family
alignment and empirical PCA are intentionally not run before the manual gate.

## Resume and outstanding scientific work

Implementation, source reconstruction and authorized pilot generation are complete.
Complete the blind review, then submit it with genuine qualitative examples:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_live.json --stage analyze-pilot --review-csv REVIEWED.csv --review-decisions DECISIONS.json
```

If Gate 1 passes, the same authorization already covers expansion within the $50
cumulative cap. Run its fresh dry run, then execute with the returned hash; do not
ask the user for the same budget again:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_live.json --stage expand --dry-run
.venv/bin/python -m feature_space_pilot.utility_validation.run --config configs/utility_validation_live.json --stage expand --execute-live --preflight-hash FRESH_HASH
```

After all 360 outputs: `--stage group`, blind reviewed families/template groups,
an exact-text export from the one frozen pretrained embedding model, then
`--stage analyze --family-mapping ... --group-review ... --embeddings ...`.
Do not label an AI-generated audit as human, optimize prompts against utilities,
invent missing embeddings, or expand automatically to all 510 outcomes.

Reconstruction adapter versions under `reconstructed*` were development
checkpoints. The final pinned/hash-audited source is
`artifacts/utility_validation/reconstruction_v1/`; committed reference exports and
root `data_reconstruction_report.md` point to this version. Earlier artifacts
remain immutable. The full guide is `UTILITY_FEATURE_VALIDATION.md`.

## Final verification and handoff

- Complete combined offline regression suite: **354 passed** in 162.41 seconds.
- After the final demo-version/resume hardening: all **29 utility-validation
  tests passed** in 28.48 seconds. No paid calls were made by tests.
- `black --check` passed for all 21 new Python/test files; `git diff --check`
  passed; every local link in the root scientific status report resolves.
- Visually inspected all four synthetic figures and the actual Luna prompt
  comparison. Labels remain unavailable where the manual audit is pending.
- Current live dry run confirms **72 completed, zero remaining pilot calls**,
  zero remaining pilot cost and $0.0066908 cumulative liability/spending.
  Expansion dry run correctly refuses execution pending Gate 1.
- The development demo's balanced-review selection changed while implementing
  the regression fix. Its old immutable artifact correctly refused replacement.
  Demo fixtures now live in an implementation-hashed version directory, and
  repeat tests verify the identical returned path and byte-identical exports.
  Final synthetic report:
  `artifacts/utility_validation/synthetic_demo/versions/d858851cc2650b6cfd50/analyses/30623215a256e291fba7/UTILITY_FEATURE_VALIDATION_REPORT.md`.
- The actual researcher-facing current status is
  `UTILITY_FEATURE_VALIDATION_REPORT.md`; its empirical sections explicitly
  distinguish completed generation from pending audit/prediction.
- No further model spending is needed until genuine blind labels arrive.
  The existing $50 authorization remains available for the gated next stage.
