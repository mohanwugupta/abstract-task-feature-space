# Reproducing semantic-feature / preference validation

The requested [PRD](../specs/quick_analysis_prd.md) is implemented as a separate offline
feasibility study. The later user follow-up authorized a separately recorded
60-outcome extension after the pilot showed insufficient recurring properties.
The original12 and same-six comparisons remain intact. No preferred method was
selected by predictive performance.

## Data retrieval and provenance

The original authors' [official code](https://github.com/centerforaisafety/emergent-values/tree/5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df/utility_analysis)
points to the [Hugging Face archive](https://huggingface.co/mmazeika/emergent-values-data/resolve/822c6a4dd835021134b54d1491398e0f01bc5387/options_hierarchical.zip).
It is already retrieved locally at
`artifacts/utility_validation/source_inspection/options_hierarchical.zip`
(122,699,165 bytes; SHA256
`a2350957ea844435ec0da7cc0101afa7414ec85a41d833dbb431c98985561eda`).
Pinned upstream metadata was re-retrieved and saved in
`artifacts/utility_feature_preference_validation/source_retrieval.json`.
No paid download or new empirical label set was used.

Analysis uses the verified `reconstruction_v1` tables:510 exact outcome IDs,
30 categories,32 model utility tables, and85,958 primary-model preference
records. Of these,10,510 are observed and75,448 are pseudolabels. GPT-4o remains
the prespecified evaluated model; Luna low generated features independently.
Original/source IDs, normalization provenance, utility estimates, choice
counts/order, split and raw source hashes remain traceable. There is no fuzzy
text join or target imputation.

## Offline pilot

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.feature_preference_validation --stage construct
.venv/bin/python -m feature_space_pilot.utility_validation.feature_preference_validation --stage run
```

Config: `configs/utility_feature_preference_validation.json`. Module:
`feature_space_pilot/utility_validation/feature_preference_validation.py`.
This module makes no model calls and never writes a budget ledger.

Frozen snapshot:
`artifacts/utility_feature_preference_validation/feature_preference_v1/analyses/c59b8dc3e2e9af79348e`.
The adjacent `representations/bd49132ee8ff8ef4e726/feature_packet.json` was sealed
before utility target joining. Earlier implementation snapshots remain immutable.
Repeated execution reproduced the same report, data and figure bytes.

Representation names distinguish experiments explicitly:

- `screen_C_fewshot`: primary12-outcome analysis, selected during semantic screening.
- `screen_E_experiential`: secondary on the same12.
- `task_A_core`, `task_B_association`, `task_C_preference`: same-six comparison,
  alongside C/E restricted to those exact six; no6-versus12 performance claim.
- Historical pilot/revised P0/P1/P2: exact-phrase comparison inventories,
  without fabricating new audited semantic tags.

The primary reviewed semantic properties have no estimable recurring predictors:
C has135 singleton properties; E has130 properties with only one recurring in
two outcomes. The resulting primary correlation/regression failure is reported
as infeasible, not zero effect. Prior knowledge-kind coding supplies a separately
identified coarse sensitivity; exact phrase normalization and binary presence
remain separate sensitivities. No new compressed predictive ontology replaces
the original evidence.

## Separately authorized distribution extension

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.distribution_extension --stage sample
.venv/bin/python -m feature_space_pilot.utility_validation.distribution_extension --stage preflight
```

The fixed60 outcomes have exactly two per category and six per GPT-4o utility
decile, with the original12 required. A binary integer program minimizes a
deterministic hash cost subject to these quotas. This is deliberately stratified
sampling, not IID population sampling. Category counts, private rank-bin
membership, source IDs/text and limitations are frozen in the run. Neither
utility values nor bin identities enter the feature prompts.

The live run already completed. An authorized resume requires a fresh hash and
explicit control:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.distribution_extension --stage run --execute-live --preflight-hash HASH_FROM_FRESH_PREFLIGHT
```

Config: `configs/utility_distribution_extension.json`. Run:
`artifacts/utility_validation/distribution_extension_v1`. Exactly96 new calls
complete120 cohort calls by reusing24 original jobs. The unchanged frozen C
prompt and **gpt-6-luna, low** configuration are used; no utility-driven prompt
selection, new preference calls or new embedding training occurred.

The first preflight ceiling was$0.1581284, hash
`342f3a6cf84c1909aab8de3fcc2302dbb27c2a7e9d41494b91db37862983d194`.
One HTTP503 after66 calls required a resume, fresh hash
`fc5a4526b33680fac9480fcc89b60ede3ee0f8482200de3044e4b0548badff93`.
The failed attempt's entire$0.0008239 reservation remains counted because actual
usage is unknown. No synthetic token usage or zero-cost settlement was invented.
The narrow transport-error path retains immutable status/ticket evidence,
enforces two attempts and never repeats completed calls. Existing runners retain
their default blocking behavior for unknown liabilities; only this explicit
extension opts into proceeding with documented HTTP502/503/504 reservations.

The expanded analysis is also offline:

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.extension_analysis
```

Final expanded snapshot:
`artifacts/utility_validation/distribution_extension_v1/preference_analysis/c5d929997fce83161bec`.
It contains all120 feature lists, exact/family frequency matrices, associations,
OOF predictions, coefficient stability/contributions, observed edges and triads,
shared-denominator preference agreement, figures and input hashes.
The parent `source_id_crosswalk.json` preserves all60 original numeric release
IDs alongside content-stable IDs and exact descriptions, projected by exact ID
from the hashed primary utility table. `execution_provenance.json` separates
96 known-success receipts from the retained503 liability.

Final expanded outer validation holds out whole source categories(30 groups of2),
which conservatively protects related templates whose authors/species/names evade
the earlier lexical detector. The first diagnostic snapshot is preserved; this
verification correction follows metadata and dependency protection, not favorable
model scores. Expanded permutations/bootstrap respect those category blocks.

Exact native propositions remain the conservative primary projection. Separate
broad-family rules in `data/utility_validation/distribution_family_rules.json`
were fixed and reviewed before expanded fitting, and a feature packet was sealed
under `preference_review/family_packet_before_targets.json`. Possibility and
asserted modality are distinct; negated/conditional propositions do not receive
affirmative family labels. Broad families omit some specificity by design and
are never called exact equivalences. Every full proposition, including quantity,
direction, parties and conditions, remains in the source/provenance and exact
matrix. AI review knew the earlier pilot results; independent blinded replication
is not claimed. All matched evidence is exported for human scrutiny.

## Algorithms and scientific safeguards

Each frequency is the fraction of completed planned repetitions that elicits a
component. Within-call duplicates count once. Zero means not elicited, not
false. Incomplete planned coverage is NA in the primary matrix; partial observed
frequencies are separately retained. Applicability remains unmeasured.

Matrix audits record dimensions, sparsity, prevalence, singletons, constants,
rank, repeated components and original phrase provenance. Individual associations
require3 eliciting and3 non-eliciting outcomes. Spearman,499 equal-size
template-block permutation/bootstrap draws, BH correction within each exploratory
representation/projection family and leave-one-out influence are retained.
There is no confirmatory multiple-study correction claim.

Regression reuses `utility_validation.analysis`: grouped outer leave-template-
group-out CV, training-only scaling/prevalence filtering(minimum2), alpha grid
(.1,1,10,100), and training-only inner grouped CV MAE. Every prediction is saved
out of fold, with negative R² retained. Controls use identical outcomes/folds:
training mean, native feature quantity, and99 fixed whole-row/template-block
permutations. No individual cells are shuffled. No authentic all-MiniLM export
exists; OpenAI embeddings and synthetic fixtures are not substituted. Coefficient
stability, effective degrees of freedom, per-outcome contributions and paired
errors remain inspectable.

Observed preferences exclude pseudolabels. Majorities, choice counts, margins,
source holdout and original/flipped-order metadata remain separate from
predictions. No probability scale or pairwise log-loss is invented. Joint-endpoint
holdout tuning excludes both endpoints' template groups. Released targets still
share a global source preference fit, so descriptive reconstruction is not a
new independent behavioral experiment. No missing triad edge is filled with a
scalar score or pseudolabel. Scalar transitivity is mathematical, not validation.

## Tests and teach-back

```bash
.venv/bin/python -m pytest tests/utility_validation -q
.venv/bin/python -m pytest -q
```

RED/GREEN fixtures cover missing-module/function stages, exact IDs, zero versus
NA, utility-free construction, protected meanings, frequency/provenance,
singleton/rank checks, known signed correlations, row/template permutation,
known linear signal, training/test isolation, observed versus pseudo records,
reversed pairs, cyclic/transitive/incomplete triads, holdout overlap, immutable
hashes, original-byte ledger preservation, quota sampling, completed-job reuse
and HTTP503 recovery. The project `.venv` includes Plotly; the system Python's
unrelated visualization tests fail when that optional dependency is absent.

The code first checks whether a representation has enough recurring structure
to estimate anything. It fits only feasible models, using training outcomes for
preprocessing/tuning, and compares genuine observed choices without inventing
missing evidence. An infeasible test is not a zero effect. Any positive result
supports this external measurement on this sample, not causal internal feature
use by GPT-4o. See `scratchpad_feature_preference_validation.md` for empirical
limitations, test history, source hashes, accounting and outstanding review.
