# Feature-space pilot artifact dictionary

## Strict binary judging and selected ambiguity recovery

See [the binary-v2 protocol and execution guide](BINARY_JUDGING_V2.md). New applicability responses use `applies: integer enum [0,1]` and `status: enum [ok]`; null/ambiguous is supported only by explicit legacy v1 parsing. Operational failures remain errors/unknowns and never become zeros.

`artifacts/feature_space_binary_retry/retry_<identity>/` contains a human-only, ambiguity-selected stage:

| Artifact | Meaning |
|---|---|
| `prepared_manifest.json`, `identity.json`, `frozen_config.json` | Immutable source/config/prompt/schema/code hashes; new v2 job identity; Luna low reasoning, Batch, two attempts, shared $100 ledger. |
| `jobs.jsonl`, `selection_summary.json` | Exactly source cells marked ambiguous, with item/feature/request hashes and original ambiguous receipt hashes. No definitive, technical-error, missing, unknown-usage or task-bank cells enter. |
| `provider_input_profile.json`, `cost_preflight_20261030.json` | New-rubric provider template counts and conservative per-request bounds; complete two-attempt stage ceiling, current liabilities, cap and ledger-dependent authorization hash. Profiles do not create model-completion jobs. |
| `applicability/` | Created only when execution/collection begins: durable new response journal, frozen Batch JSONL, custom IDs, acknowledged batches, provider output/error files, and reservations/usage receipts. |
| `effective_cells.csv`, `effective_matrix_partial.csv` | Explicit overlay: preserve original v1 binary values and fill only selected ambiguous cells with validated v2 responses. Each cell records effective rubric and old/new provenance. This is a mixed-rubric representation; nonselected and failed cases remain unknown. |
| `run_state.json` | Current selected-stage progress, cost checks, effective coverage and unresolved/held/exhausted states. No task candidate expansion. |

The prepared empirical selection contains 81,161 human ambiguous cells; its measured two-attempt ceiling is $22.03766430 above $47.51803943 prior spending/reserved liability. Preparation does not authorize or submit paid inference.

## Latest human comparison refresh

`artifacts/feature_space_human_refresh/results/human_comparison_<identity>/` contains the [post-judgment human comparisons](../reports/HUMAN_COMPARISON_REFRESH.md). All inputs are human-experiment discoveries; task-only columns are excluded. The normative comparison retains the same 36 Vinson concepts and all 1,029 published human coordinates. The full human-only applicability checkpoint is 60 × 5,233 with 230,271 definitive cells; the selected Vinson matrix has 135,414/188,388 definitive cells.

| Artifact | Meaning |
|---|---|
| `rsa_generation_full_output.csv`, `figure_generation_full_output.*` | RSA using all accepted generated features, counting canonical presence once per repetition. Equal generation calls do not imply equal output yield; the earlier first-ten analysis remains separately available. |
| `applicability_<scope>_<prompt>.csv` | Binary applicability with explicit `?` unknowns. `all_human` pools features discovered by that prompt anywhere in the human experiment; `vinson_only` restricts discovery origins to the 36 selected Vinson targets. Combined is the union, not a sum of overlapping prompt columns. |
| `rsa_applicability.csv` | Complete-column common-space and jointly observed conditional-pair comparisons, full/content-only variants, all/within-type concept-label permutation tests, Holm groups, zero-norm diagnostics, coverage and pairwise coordinate counts. An unavailable coefficient is not zero. Conditional pairs use different coordinates and are explicitly exploratory. |
| `similarity_*.csv`, `shared_known_*.csv`, `permutation_nulls/` | Similarity matrices in identical concept order, coordinate denominators per pair and preserved null distributions. Unknowns are never imputed as feature absence. |
| `feature_pool_membership.csv`, `complete_column_audit.csv` | Prompt/discovery-origin pool membership, grammatical-screen flags and exact columns definitive across every concept. Complete-column selection can bias the retained vocabulary. |
| `rsa_observation_mask.csv` | Separate observability diagnostic: 1 means a definitive judgment was recorded; 0 means unresolved. This mask is not an applicability representation or zero-filled feature matrix. |
| `semantic_alignment_generation_coverage.csv` | Full canonical generation units versus original first-ten matching scope. P0 has 971 additional unscored units; these are not unmatched or invalid, and its old aligned cosine does not cover them. |
| `summary.json`, `scientific_report.md`, `figure_*.svg/png` | Before/after coverage and cell transitions, full-output RSA, scoped semantic alignment, judged-space comparisons and scientific interpretation. No new human reliability ceiling or abstract feature strings. |
| `source_checkpoint.json`, `source_preservation.json`, `manifest.json` | Input/output hashes, source preservation, code/library identities and zero-API-cost accounting. Historical sealed outputs are verified separately from runtime source views legitimately changed by the earlier authorized API continuation. |

Use `python -m feature_space_pilot.human_refresh --verify <export>` to verify the results and preserved source data. See the linked guide for all offline reconstruction commands.

## Current human validation and target-local task analyses

`artifacts/feature_space_collaborator/followup_<identity>/` is the current primary export, linked by `latest.json`. All analyses are offline. The human and task experiments remain separate; previous experiment exports below are preserved.

| Current artifact | Meaning |
|---|---|
| `human/human_frequency_vectors.csv`, `human_feature_coordinates.csv` | 36 selected word-plus-original-type concepts × all 1,029 original frequency coordinates. `vf_####` preserves original index, including two duplicated text labels; no weights or coordinates are discarded. |
| `human/concept_order_and_raw_crosswalk.csv` | Exact shared concept order, raw index, source word/type and model-facing stimulus. Homonymous noun/verb/object rows are distinct. |
| `human/llm_frequency_vectors_P*.csv`, `llm_binary_vectors_P*.csv` | Independent human-experiment vocabulary; feature count is the number of three repetitions containing a canonical feature, once per repetition. Primary first-ten-per-call normalization preserves comparable generation budgets; the bank itself is uncapped. |
| `human/generation_occurrences.csv`, `generation_coverage.csv` | Every selected proposition, original index/job/hash and repetition; planned/accepted calls and actual input/output tokens. Incomplete sampling is not interpreted as generation absence. |
| `human/human_similarity.csv`, `similarity_<variant>_P*.csv` | Identically ordered concept cosine matrices. Zero means a defined orthogonal pair; `?` means undefined zero-norm cosine. Diagonal is retained in data and hidden in the main figure. |
| `human/rsa_primary.csv`, `upper_triangle_similarities.csv` | Primary Spearman effect across 630 pairs, 9,999 two-axis concept-label permutations, two-sided +1 p-values, Holm-adjusted primary p-values, zero-pair proportions and availability. Pairwise entries are not independent observations. |
| `human/rsa_sensitivities.csv`, `permutation_nulls/*.npy` | Binary, content-only, raw-surface, within-original-type null and all-output sensitivities. Seed, library versions, tie policy, null design and code hashes are frozen. Sensitivities are exploratory. |
| `human/shared_pair_feature_evidence.csv`, `metalinguistic_column_audit.csv` | Actual canonical and original propositions responsible for nonzero similarities; transparent linguistic screening explains content-only exclusions without consulting human labels. |
| `human/semantic_inventory_audit.csv`, `semantic_mapping_audit.csv` | Existing matcher audited against typed raw norms and original generation provenance. Other-sense labels are excluded. Duplicate labels are mapped only to a unique active original coordinate, otherwise withheld. Per-proposition mass, evidence hashes, related/uncertain labels and disagreements are retained. |
| `human/aligned_*_vectors_P*.csv`, `feature_aligned_cosine*.csv`, `alignment_summary.json` | Supervised, target-conditioned projection onto the 1,029 coordinates. At most one unit of mass per canonical proposition/repetition is split across clear labels; per-label mass is capped before averaging. Binary and single-label-only sensitivities are separate. Empty projection cosine is undefined, not zero. |
| `human/unmatched_generated_features.csv` | Unmatched and unscored canonical generation units with actual propositions and provenance. Unmatched does not mean invalid. Family denominators count repetitions, not just distinct strings. |
| `human/published_reliability.json`, `human_reliability.md` | Exact publication metrics, unit, sample, procedure, value, pages and citations. Coding agreement/consensus rules are not participant-similarity ceilings. No participant LOOCV is performed. |
| `human/harpaintner_status.json`, `harpaintner_aggregate_reference.csv`, `human_stimulus_provenance.json` | SM/IS-E/SC/VA category summaries and original German/English provenance. Quantitative comparison is unavailable pending reviewed translations and generated category coding; no human feature strings are invented. |
| `task/target_inventories/<target>/inventory.json`, `scope.json`, `judgments.csv` | Independently consolidated target-local candidates, source prompts/repetitions, own bank hash and native applicability only. `?` retains ambiguous/invalid/missing evidence. Shared canonical IDs never expand another target's scope. |
| `task/primary_local_judgments.csv`, `target_inventory_summary.csv` | Irregular union of 713 native cells with explicit old feature/provider IDs, semantic reuse proofs and original receipt hashes. No new rectangular cross-task applicability matrix is produced. |
| `task/generation_features.csv`, `generation_call_metrics.csv`, `target_prompt_metrics.csv` | Every raw accepted task proposition and original generation/model/prompt provenance, local verdict, cue coding, planned/accepted repetitions and per-target prompt summaries. Missing jobs have no fabricated feature counts or rates. |
| `task/prompt_comparison.html`, `prompt_comparison_full.md` | Readable P0/P1/P2 columns for all targets and all three repetitions, full descriptions and literal prompts, local judgment badges and per-target summaries. No server, external scripts, API key or network is needed. |
| `task/prompt_summary.csv`, `level_prompt_summary.csv`, `prompt_feature_patterns.csv` | Descriptive cue proportions and observed prompt membership. Main rates average calls within target, then the same 13 completely sampled targets. Level tables retain missing coverage. Cue labels are provisional, not semantic gold or preference signs. |
| `task/near_duplicate_candidates.csv`, `manual_review.csv` | Reviewable lexical similarity with protected-meaning flags; representative cases include original job, repetition, model/hash and actual proposition. No automatic corrections or human approvals. |
| `task/discovery_compositions*.csv` | G(T), G(S), G(T+S) discovery membership, equal-planned-call/full-sample coverage and native-only applicability. Non-generation is not inapplicability. Original task-only comparison IDs preserve shared phrase provenance independently of local reconsolidation; this registry never adds a judging cell. |
| `task/targeted_validation_design.json` | Separate non-executing selective design. Existing compatible historical responses are marked for possible reuse; unresolved/new calls need explicit cost preflight and authorization. No 0/0/1 interaction is inferred from generation absence. |
| `human/figure_H1_*`, `figure_H2_*`, `task/figure_T1_*`, `figure_T2_*`, `figure_T3_*` | PNG/SVG similarity matrices, supervised aligned cosines, own-target validity counts, empirical prompt profiles and discovery-only composition. |
| `motivation.md`, `scientific_report.md`, `human/scientific_report.md`, `task/scientific_report.md` | Collaborator framing, scientific findings, limitations and next questions. No causal/internal feature-use or preference model is inferred. |
| `manifest.json`, `source_checkpoint.json`, `source_preservation.json` | Recursive output hashes, source byte hashes, original journal prefixes, module/library identities and preservation verification. Original artifacts/manifests/jobs/ledgers are unchanged; zero model calls and zero additional paid cost. |

Verify with `python -m feature_space_pilot.collaborator.run --verify <export>`. Existing versions are immutable. Outputs inside any original empirical source directory are rejected.

## Preserved experiment-separation checkpoint

Earlier separated artifacts live under `artifacts/feature_space_experiments/separated_<checkpoint>/human/` and `.../task/`. Their banks preserve the experiment distinction, but their rectangular cross-task matrix is historical exploration. Each bank was reconstructed from its own original generation provenance. Independently generated identical propositions remain eligible in both experiments. Current task judging is target-local, as above.

| Corrected artifact | Meaning |
|---|---|
| `human/human_feature_bank.json`, `task/task_feature_bank.json` | Independent experiment-qualified `bank_id`, `inventory_hash`, full uncapped `features`, `origins`, local `review_decisions`, `blocked_chains`, explicit old/new mappings and transfer audit. `hf_` and `tf_` IDs have separate namespaces even for identical text. |
| `feature_inventory.csv`, `feature_origins.csv` | Complete propositions and accepted raw phrases with source item/run/record/job, generator, family, repetition, attempt, raw index, original phrase ID, pooled canonical ID and new canonical ID. |
| `generation_provenance.jsonl`, `generation_jobs.jsonl` | Original generation attempts and literal planned requests, preserving model/revision/prompt identity and rejected responses. No feature regeneration. |
| `consolidation_decisions.json`, `consolidation_transfer_audit.csv` | Only locally supported direct equivalences can consolidate. `not_local_pair` excludes cross-experiment endpoints; `unsafe_review` flags protected-meaning/provenance failures. Complete-link evidence prevents hidden transitive bridges. |
| `old_to_new_feature_ids.csv` | Pooled ID/proposition → experiment ID/proposition. `reusable_meaning` and `proof` identify exact propositions, declared safe rewrite proofs, direct reviewed equivalence, or review-required mappings. ID changes alone do not trigger calls. |
| `matrix_scope.json` | Independent item and feature identities, bank hash, primary status, dimensions, judge configuration, and explicit unknown policy. Human scope is 60 × human vocabulary; task scope is 15 × task vocabulary. |
| `applicability_matrix.csv`, `applicability_cells.csv` | Complete experiment cross-product. Observed integer 0/1 and `?` unknowns; internal -1 is serialized as `?`. Per-cell audit distinguishes reused binary, ambiguous, invalid, conflicting, usage-unknown, incompatible and missing evidence. |
| `binary_matrix.csv` | Exists only for a fully resolved experiment; never fabricated by replacing unknowns with zeros. |
| `reused_judgment_receipts.jsonl`, `rejected_judgment_receipts.csv`, `judgment_reuse_audit.json` | Original source/record/prompt/payload identities, proposition meaning proof, evidence and status. Reuse requires compatible item content/language, rubric, literal original prompt and model/decoding payload. Conflicting binaries remain unknown. |
| `generation_coverage.csv`, `missing_generation_jobs.csv` | Accepted/planned samples and original failed/missing jobs, independently per experiment. |
| `human/human_validation.json`, `semantic_recovery.csv`, `stratified_recovery.csv` | Provenance-checked reuse of the independent human-label matcher. Comparison caps normalize prompt families without capping the bank. Objects and events/actions are reported separately; no abstract feature-list recall or truth precision is invented. |
| `human/aggregate_category_reference.csv` | Supplied aggregate Harpaintner category proportions, not individual human feature strings. Quantitative comparison remains unavailable without translation/coding review. |
| `human/discovery_curves.csv`, `saturation_summary.csv` | All-generated and protocol-normalized discovery, with fixed complete cohorts across families/repetitions and separate stimulus groups. Three samples do not establish asymptotic saturation. |
| `task/semantic_annotations.csv`, `semantic_family_counts.csv` | Provisional overlapping semantic families, specificity, functional/evaluation/relevance candidates, exact offline cue evidence and `human_reviewed=false`. Supplementary metadata only; no preference signs or new semantic equivalences. Counts can overlap. |
| `task/family_shared_distinctive.csv`, `instance_shared_distinctive.csv` | Full proposition contrasts. Family presence is any observed yes; absence requires every family item no. Instance contrasts use the concrete tasks only. Unknowns prevent distinctiveness claims. |
| `task/transitions.csv`, `transition_summary.json` | Domain/type/instance and parent/situated changes: retained, gained, lost/disagreement, absent or unresolved, with proposition text. |
| `task/compositionality.json`, `composition_features.csv` | All six situations × P0/P1/P2 × equal-call/full-sample analyses. Actual propositions, T/S/TS values, discovery membership, component omissions, 0/0/1 candidates, missing samples and token counts. Discovery novelty is not confirmed relational emergence. |
| `task/coapplicability_patterns.json` | Identical complete binary profiles with full membership and explicit complete-case coverage. Same profile is not semantic equivalence. |
| `task/diagnostic_set.csv`, `diagnostic_flags.csv`, `quality_audit.json` | Modest balanced review sample plus every screening flag. Suspected issues, unresolved evidence and verified corrections are separate. Heuristics never change matrix values; no human approvals are inferred. |
| `task/behavioral_validation_candidates.csv` | Functional/evaluation candidates for later testing; excludes features flagged for cross-domain, inheritance or linguistic problems. No positive/negative preference values or internal feature-use claims. |
| `task/figure_A_task_feature_space`, `figure_B_abstraction`, `figure_C_compositionality` | Primary PNG/SVG task figures. Exact displayed examples are exported separately; display selection does not limit the full feature bank or analyses. |
| `source_checkpoint.json`, `source_preservation.json`, `manifest.json` | Frozen original hashes, complete-line prefixes of growing journals and budget ledger, original source identities, code identity, final preservation verification and recursive output hashes. Original empirical files remain unchanged; append growth by active inference is allowed. No API calls, source writes or paid costs. |

Run `python -m feature_space_pilot.experiments.run --verify <export>` to verify the sealed outputs, immutable originals and original journal prefixes. Output directories inside empirical source runs are rejected. Existing corrected exports are immutable; a new evidence/code checkpoint gets a new export ID.

## Preserved original pilot format

Original run artifacts live under `artifacts/feature_space_pilot/<run_id>/`. These and the `feature_space_full/` pooled studies are preserved historical/secondary representations. The original feature-cap rules below do not apply to corrected primary banks.

Text uses UTF-8. Hashes are SHA-256. Structured objects are canonical JSON (sorted keys, compact separators, Unicode preserved, no NaN) when hashed; file hashes cover verbatim bytes. Human reference content is evaluation-only and never used as generator context.

| Artifact | Fields / meaning |
|---|---|
| `stimuli.jsonl` | Frozen item order; `item_id,text,target_type,level,parent_id,task_id,situation_ids,source_dataset,language,selection_stratum,translation_status,content_hash`; optional `split,source_text`. |
| `generation_jobs.jsonl` | `job_id,item_id,item_hash,prompt_family,replicate,seed,seed_policy,model_id,model_revision,decoding,system,user,cap,protocol,prompt_version,prompt_hash`. Each row is one independent request. Reservation amount/ticket is attached per attempt in the ledger and response journal. |
| `generations.jsonl` | Append-only attempts: job/prompt/model/replicate/seed provenance; `raw_response,response_hash,parse_status,error,usage,latency_seconds,budget_ticket,attempt,record_hash`; successful rows add `features`. Empty lists are valid; invalid responses are retained. |
| `feature_candidates.csv` | Every raw phrase and `normalized,job_id,origin_item,prompt_family,replicate,raw_feature_index,feature_id,selected,normalization`. Selected=false records candidate-cap exclusions. |
| `feature_bank.csv` | Frozen `feature_id,text,cluster_id,inventory_hash,merge_decisions`. IDs derive from conservative canonical phrases. Inventory order is label-blind hash order, capped at 200. |
| `merge_review.csv` | `left,right,decision,reviewer,reason`. Similar wording is a pending review, never an automatic semantic merge. |
| `judgment_jobs.jsonl` | Frozen complete selected scope; item and feature ID, job ID, literal isolated prompt, prompt hash and rubric version. |
| `judgments.jsonl` | Append-only primary judge attempts with raw responses, usage and hashes; successful JSON adds `item_id,feature_id,applies,status,evidence`. `ambiguous/null` is retained. |
| `judgment_audit.jsonl` | Unresolved primary judgments. Invalid responses remain in `judgments.jsonl` with parse_status=error. |
| `binary_judgments.csv` | Unique resolved `(item_id,feature_id,rubric_version,judge_model)` rows; integer `applies` 0/1, `evidence,prompt_hash`. Human adjudications name the reviewer in judge_model. |
| `matrix_scope.json` | Frozen `item_ids,feature_ids`, declared policy and `excluded_combinations`. Scope is the complete stage cross product. Different stages are excluded, not padded with zeros. |
| `binary_matrix.csv` | `item_id` then columns by feature ID; every value is 0/1. File exists only after the complete scope is resolved. |
| `frozen_config.json` | Initial config snapshot; stores key environment variable names only. Never contains credential values. Local `.env` credentials are loaded only for explicit live execution and are never included as run artifacts. |
| `frozen_prompts.json` | Literal versioned template texts; constructed per-request texts also appear in job plans. |
| `frozen_source_registry.json` | Reference kind, source paths/URLs, codebook, language, instructions, permission constraints and hashes. Synthetic sources remain labeled synthetic. |
| `synthetic_human_reference.csv` | Offline-only read-only fake norm table, hashed and ingested by the reference loader. It does not represent human participants. |
| `preflight.json` | Initial read-only planning result copied into the run after execution begins: CSV/JSONL input byte hashes in `input_hashes`, complete/plannable counts, worst-case token and USD bounds, blockers, model capability deviations and design/preflight hashes. |
| `evaluation_inputs.json` | Current manual adjudications, relational review, category coding and embedding artifact references. Separate from frozen generation inputs. |
| `human_norm_comparison.json` | Per-item/family cap-normalized list-relative recovery, source-specific human/category profiles and reviewed generated profiles with coding coverage; source/subset geometry and participant split-half availability flags; `item_availability` reports missing source or unreviewed alignment per item. |
| `embedding_rdm_comparison.json` | Pinned vector-model provenance and generated/human geometry comparisons, or explicit unavailable reason. No automatic paid embedding calls. |
| `discovery_curves.csv` | Item/family/replicate cumulative produced and unique discoveries, lexical redundancy and confirmed valid unique yield. Unjudged propositions are not classified false. |
| `task_level_feature_audit.csv` | Every case feature at every level: source item/task/parent/situations, phrase, family/replicate/canonical ID, selection/applicability, inherited discovery, newly generated and newly applicable indicators. |
| `compositionality_audit.json` | Six explicit compositions. Component/direct banks, applicable baseline and union, discovered novelty, applicable gain, interaction candidates, manually confirmed interactions, overlap, equal-call counts, per-family `sampling_allocation` (task/situation/direct replicate counts), actual tokens and gain per call/token. Odd extra component samples alternate by frozen composition/family order. Also preserves full discoveries before equal-budget subsampling. |
| `interaction_review.csv` | Candidate task×situation relations requiring manual confirmation, reviewer and note. |
| `manual_relational_audits.json` | Explicit submitted reviewer/boolean/note decisions; a boolean without a reviewer is rejected. |
| `novel_feature_audit.csv` | Reproducible hash sample of generated propositions for blinded manual clarity/applicability/nonredundancy review. Sample is not automatically judged valid or false. |
| `judgment_disagreement_review.csv` | Sample of item/feature cells for independent manual binary review; primary judgment labels and source model are withheld. |
| `cost_report.json` | Cumulative accounted USD, remaining cap, unsettled full reservations, stage subtotals, provider-reported input/output tokens, billing/demo status and estimate limitations. |
| `reconciliation_fixture.json` | Synthetic inputs, integer-cent exact-ID/currency matching policy, expected report schema and deterministic reference output. No real customer data. |
| `decision_memo.json` | Scale-up recommendation and rationale; synthetic/unresolved runs cannot establish scientific success. |
| `pilot_report.md` | Human-readable results, six composition summaries/examples, assumptions, limits, spending and decision. |
| `manifest.json` | Design/config/source/prompt/fixture/model/seed provenance, optional git commit, planned/completed generation/judgment counts, inventory hash, journal checkpoints and every artifact hash. Status is complete, partial or needs_adjudication; demo flag distinguishes engineering from scientific completion. |
| `manifest_history.jsonl` | Append-only prior manifest snapshots when a partial run resumes or reviewed evaluation inputs change. |

`budget_live.jsonl` and `budget_demo.jsonl` sit above individual run folders. `reserve` entries bind a ticket/job/stage to a worst-case USD liability; `settle` entries replace the reservation with provider-token cost; `overage` records actual cost and stops execution. Unknown usage remains reserved. The adjacent lock file coordinates processes. Keep a single live ledger across the entire pilot.

Source inventory and selection files live in `data/feature_space_pilot/`; retain raw norm files read-only and separately from generator prompts.

## Separate automated semantic matching

`artifacts/feature_space_semantic_matching/<analysis_id>/` contains exploratory model-scored alignments, described in [AUTOMATED_SEMANTIC_MATCHING.md](AUTOMATED_SEMANTIC_MATCHING.md). Human labels are supplied only to this separate evaluation grader, never to the original generator. Original primary metrics and journals are unchanged.

`inventory.json` holds `items`, per-item `norm_features` (`human_id,label,categories`), deduplicated `propositions`, and local `origins` (`generation_job_id,prompt_family,replicate,raw_feature_index,comparison_cap`). `jobs.json` groups up to five propositions with every norm label for that target; origin metadata is absent from API payloads. `rubric.json`, `config.json`, `source_provenance.json`, `code_hashes.json` and `token_counts.json` pin the contract and provider-count evidence.

The separate `judgments.jsonl` stores each attempt's semantic job, exact IDs, raw response/hash, disjoint `matches,related,uncertain` arrays, evidence, usage and ledger ticket. `semantic_pairs.csv` exports assigned pairs; remaining labels imply no match only after a complete valid response. `semantic_recovery.csv` contains per-item/family/repetition coverage, `recall` (null if incomplete), `observed_recall_lower_bound`, `recall_including_uncertain`, unique recovered IDs and `human_reviewed=false`. Final family summaries and figures use identical completely scored targets across all three families. No feature absent from the human inventory is automatically false.

`analysis_manifest.json` records source/code/input hashes, planned/completed requests and propositions, control status, own accounted cost and shared ledger cost. Synthetic fixtures explicitly set `demo=true,billed_execution=false` and carry nonempirical labels; live execution is distinct. Figures require successful synthetic logical controls, which do not measure semantic-grader validity.


## Independent matching baselines

`artifacts/feature_space_baselines/baseline_<design>/` stores the separate [baseline comparison](MATCHING_BASELINES.md). `identity.json` binds the inventory, source-matching analysis/grader, settings and code hashes. Frozen embedding jobs contain exact contextualized text IDs, `/v1/embeddings` request bodies and explicitly labeled UTF-8 byte/token upper bounds. The shared live ledger records `embeddings` stage tickets. `embeddings.jsonl` stores hashed usage/response receipts, Batch IDs, ordered text IDs and hashed `.npy` vector-file references; raw vectors remain in provider output plus validated binary vector files rather than duplicated in the receipt journal.

Each `reports/<checkpoint>/pair_scores.csv` contains the complete within-target Cartesian pair universe, lexical scores, optional embedding cosine and `judge_relation` (`matches,related,uncertain,no_match,unscored`). `judge_label` is 1 for clear matches, 0 for related/no-match and null for uncertain/unscored. Per-method `thresholds/*.json` freeze development evidence, threshold and selection metrics. `summary.json` lists complete/incomplete cohorts, uncertain exclusions, confusion counts and precision/recall/F1 relative to Luna. No entry is human gold or semantic approval. `report_manifest.json` seals source evidence and artifact hashes; `latest_report.json` is a pointer, and immutable checkpoints are not regenerated for provider-status-only changes.

## Read-only visualization artifacts

`feature_space_pilot.viz` reads one verified run and writes separately under `artifacts/feature_space_visualizations/<run_id>/v1/`. `figure_manifest.json` records the exact source-manifest digest, evaluation fingerprint, visualization module hashes, renderer versions, analysis config/seed, selected counts, captions and underlying-data digests. Source runs and references are never resealed or altered.

The offline `index.html` gallery links PNG/SVG/PDF, tidy JSON/CSV, and `feature_inspector.html` (canonical propositions, source phrases/items/prompts/replicates, full target text, independent evidence and merge/manual-review provenance). Synthetic exports have `synthetic_` filenames and an explicit nonempirical banner. Gated or integrity-blocked figures get status pages rather than fabricated values.

Interactive/export state semantics: `1` applicable, `0` independently judged inapplicable, `?` unresolved/missing, `N/A` outside declared scope. Excluded candidates remain unjudged proposals; origin filters do not relabel applicability. See `VISUALIZATION_EXPLORER.md` for exact commands and interpretation rules.


## Supplied human CSV inputs

`human_norm_pilot_60_stimuli.csv` is the default model-target inventory; `human_norm_pilot_abstract_24.csv` is its cross-checked evaluation-only abstract companion. Both byte hashes are pinned in config and recorded as `input_hashes` in preflight/design/manifest provenance. Human category values and ratings are excluded from model prompts.

Imported registry items retain `source_dataset_original`, `source_language`, `source_text`, publication row/reported digest, translation status, raw CSV hash and `source_split`; canonical source IDs and deterministic frozen `split` assignments are separate. The source files themselves are never rewritten. The historical 36-item JSONL remains available for older configurations.

The offline input-audit CLI writes `stimuli.jsonl` (60 hashed items), `abstract_category_shares.csv` (96 source-item/category rows) and `input_manifest.json` (input/output hashes, counts and scientific limits) under a separate output directory. Its `count` field contains rounded proportions, explicitly marked `rounded_category_proportions`, rather than integer production counts. An audit is not a scientific run or publication verification. See [HUMAN_INPUTS.md](HUMAN_INPUTS.md).


## Scientific and budget preflight amendment

`Data Sheet 1.xlsx` is the pinned, read-only user-supplied Harpaintner workbook. `references/harpaintner_crosswalk.json` records the exact 24-row match against its 296-concept sheet; `publisher_download_verified=false` preserves chain-of-custody limits. Vinson raw/derived rows are independently cross-checked. The historical `budget_amendment.json` records English, GPT-5-mini-low, three repetitions, label-blind bank150, role token envelopes, <=$100 summed stage allocations and combined 75×150 scope.

`pilot_abstract_translation_review.csv` holds original German, published loose English, reviewed English, named reviewer and pending/approved/rejected decisions. It is hash-pinned; no pending entry is treated as reviewed. Registry `stimulus_condition`, `english_text`, `original_german` and `translation_review` preserve the declared cross-language condition. Vinson `text` adds the published noun/verb marker while `source_text` retains the norm lookup key.

`preflight --campaign` returns both stage plans, combined remaining liability plus actual cumulative prior spend, stage/cumulative blockers and readiness. Individual stage entrypoints also enforce combined budgets. Token audits distinguish payload bytes, model-tokenizer payload tokens, explicit framing reserve and conservative input bound; detailed tables are exported separately. Unknown mappings and oversize payloads fail before reservations/transport. Journals record `token_budget`; actual provider usage settles cost and envelope breaches stop execution.

`human_norm_comparison.json.category_geometry` contains conditional supplementary Euclidean RDMs of reviewed category proportions, common item/category order and item-bootstrap comparison. It requires >=4 aligned items and complete independent coding for compared generated profiles; it is separate from `geometry` binary-feature Jaccard. Unsupported feature recall/participant reliability remain unavailable.

`calibration_<id>/attempt.jsonl` and `result.json` are isolated explicit one-call diagnostics with real schema/usage/ledger settlement, not scientific pilot rows. The original supplied `pilot_prompt_size_audit.json` remains historical byte-only data, not the current tokenizer audit. Full preparation/execution instructions: [PREFLIGHT_WORKFLOW.md](PREFLIGHT_WORKFLOW.md).


## Progress and Batch execution

`configs/feature_space_pilot.json` now selects future Luna-low Batch runs; `feature_space_pilot_mini_online.json` preserves the earlier model settings. A frozen run's config remains its provenance. The new execution amendment is in `batch_execution_amendment.json`; the scientific v2 amendment is historical and unchanged.

`batch_state.json` is atomically written, content-hashed state with frozen-config hash, per-request task metadata/custom IDs, ledger tickets, exact payloads/token counts/prices, provider batch/file IDs, lifecycle status and ingestion markers. `batch_input_<key>.jsonl` is the hash-pinned API submission. `batch_output_file_id_<key>.jsonl` and `batch_error_file_id_<key>.jsonl` preserve raw provider responses. These are included in the ordinary sealed run inventory. Do not edit or delete state to retry an uncertain submission.

Primary `generations.jsonl`/`judgments.jsonl` retain the original schemas and hashes, adding `execution_mode`, `batch_id` and `batch_custom_id` for Batch attempts. IDs join unordered provider output to frozen jobs. Usage settles the existing shared ledger once. Provider-counted `token_budget` records distinguish exact provider counts plus reserve from offline byte-based planning bounds.

The `status` command produces read-only approximate live snapshots rather than sealed artifacts. Completed calls include ambiguous results; resolved 0/1 cells are counted separately. Ledger spending is cumulative across runs and includes outstanding reservations. New process progress messages use stderr; final JSON uses stdout. See [BATCH_AND_PROGRESS.md](BATCH_AND_PROGRESS.md).


`batch_concurrency_amendment.json` declares the 16-chunk / 10-million-input-token scheduling window. It changes execution concurrency, not scientific scope or model settings. On the original Mini run, `execution_amendment.json` pins immutable input hashes, the old judgment prefix length/hash, original design hash, same-model Batch execution config and execution code hashes. The sealed manifest retains original scientific provenance and separately records execution amendment/model/code provenance. Continuation shares the original ledger, validates every primary receipt against its original reservation, and refuses scientific/execution drift.


`execution_amendment_history.jsonl` is an append-only sequence of superseded execution amendments. A collector-only repair records changed file names, reason, UTC timestamp and prior amendment hash in the current amendment's `collector_repairs`. Scientific input/config/journal pins remain identical. `batch_state.json` may mark a chunk `reconciliation_pending`; its requests and tickets stay held while other chunks are collected. Network failures are recorded by safe exception class, without provider bodies or credentials. Watch mode retries temporary transport failures with a fresh preflight hash and never blindly repeats an uncertain create.

## Complete shared global bank and matrix

The separate `feature_space_pilot.full` workflow writes `artifacts/feature_space_full/projects/full_<design>/`. It never overwrites the original 150-feature experiments. See [FULL_FEATURE_SPACE_PILOT.md](FULL_FEATURE_SPACE_PILOT.md) for execution and interpretation.

| Artifact | Meaning |
|---|---|
| `identity.json`, `frozen_config.json`, `source_frozen_inputs.json`, `stimuli.json`, `literal_binary_prompt.json` | Immutable source/job-plan, code, model, rubric and 75-item identity. |
| `closed_generations.json`, `equivalence_jobs.json` | Frozen after all planned source generations succeed; original receipt hashes retain their source meaning. |
| `banks/<snapshot>/bank.json`, `feature_bank.csv` | Every accepted canonical feature, with stable column inventory hash and no frequency/size cap. Snapshot hash also binds origins/review evidence. |
| `feature_origins.csv`, `feature_exclusions.csv` | Every accepted raw phrase → canonical ID, source item/job/family/repetition/model/attempt/hash; parseable rejected-attempt phrases have explicit exclusions. |
| `frozen_global_bank.json`, `global_matrix_scope.json` | Final bank and full item × column cross-product, frozen only after source completion and semantic-assistance closure. Uncertain equivalences remain separate. |
| `equivalence/equivalences.jsonl` | Candidate-to-candidate bidirectional entailment, seven preservation checks, raw evidence and model receipts. Separate from generated-to-human-label matching; never human approval. |
| `provider_input_profile.json`, `equivalence/provider_input_counts.json` | Provider counts bound to exact templates/payloads/settings. Atomic feature-byte additions and framing margins remain explicitly estimated. |
| `applicability/judgments.jsonl`, `reuse_receipts.json` | Atomic binary attempts and strict compatible reuse with original source hashes; failed/ambiguous evidence never becomes zero. |
| `*/batch_state.json`, `*/completed_batches.jsonl`, raw Batch files | Active acknowledgement/reconciliation state plus hashed durable archive. Unknown acknowledgement liabilities remain held. |
| `*/unlocated_prior_requests.json` | Existing request reservations lacking located receipts; held for reconciliation instead of duplicated. |
| `full_manifest.json`, `current_cost_report.json`, `latest_report.json` | Current operational/scientific status, refreshed whole-stage costs and immutable report pointer. Matrix completion is separate from scientific review completion. |
| `reports/<checkpoint>/semantic_review_queue.csv`, `blocked_equivalence_chains.json` | All retrieval proposals including protected-incompatible pairs, pending decisions and unsupported transitive merges. Retrieval is not exhaustive. |
| `binary_matrix.csv` / `applicability_matrix_partial.csv` | Complete 0/1 matrix only when resolved; otherwise full scope with `?`. Unknown never means false. |
| `blocked_cells.csv` | Every unresolved item/feature/proposition, reason and next-attempt upper-bound cost. Source additions may expand the provisional inventory. |
| `task_level_feature_audit.csv`, `task_applicability.csv`, `task_shared_distinct_features.csv` | Actual propositions/provenance across hierarchy/situations, all global task cells, and concrete-task shared/distinguishing labels requiring known values on both sides. |
| `compositionality.json`, `interaction_review.csv` | Full/equal-call discovery comparisons, applicability, discovery gaps and candidate interactions. Named interpretation required for confirmation. |
| `feature_space_structure.json`, `legacy_150_coverage.csv`, saturation exports | Complete vocabulary coverage, applicable lower bounds, gated global geometry, fair same-global-judge subset comparisons and uncapped/comparison-cap discovery curves. |
| `observed_usage.json`, `cost_report.json` | Observed input/output usage by operation/model, missing usage, existing liabilities, full primary cost, diagnostic all-retry bound and current authorized retry-funding stage. |
| `scientific_report.md`, `task_case_studies.md`, `completion_plan.md`, PNG/SVG/PDF | Human-readable evidence and costed next steps. Unsupported geometry is explicitly withheld. |

The funding policy preflights all remaining primary cells before invalid retries. After outstanding requests finish, all known eligible invalid retries must fit as one stage or no new retries are submitted. Two attempts maximum, the original stage allocations, and the cumulative $100 cap remain fixed. No new budget ledger is introduced.

Overnight amendment (27 October2026): `generation_checkpoint.json` freezes all available accepted generation receipts and source identities; `generation_scope_closed=true` permits execution without claiming `source_generations_complete=true`. `missing_generation_jobs.csv` lists each absent planned job. Late source successes do not mutate this bank. `stage_budget_policy=shared_total_only` explicitly removes partition allocations for the full controller while preserving the shared cumulative$100 lock/reservation/settlement guard and all old liabilities.

Immediate migration: `full_immediate_<design>/` preserves the same frozen bank, items, literal rubric and model configuration. `applicability/dispatches.jsonl` binds each pre-reserved HTTP attempt to its payload hash; `judgments.jsonl` stores raw-response hashes, usage, execution mode and parsed evidence; `transport_rejections.jsonl` audits bounded non-inference admission retries. Source `cancellation_proofs.jsonl` reconciles provider counts and raw file IDs/hashes before labeling unexecuted cancellations. Immediate measured input profiles retain75itemtemplates,5,825featureoffsets and150cross-item validation pairs. All actual billing uses standard prices; compatible Batch results are reused without charging again. See IMMEDIATE_APPLICABILITY.md.
