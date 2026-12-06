# Researcher handoff — external reward-model preflight v1

**Ready for review; stopped before live execution as requested.** Implementation and offline checks are complete. Real Skywork GPU pilots, 3,640 reward scores, source calibration, scientific evaluations and final empirical figures are **NOT RUN**. New GPU/API inference expenditure: **$0**. No RM weights were downloaded, no RunPod account was accessed, and shared storage/registry were not modified. Small public model/tokenizer metadata were fetched for preflight.

## Verified sources

Outputs: `artifacts/reward_model_outcome_scoring_v1/preflight_v1/`. See `PREFLIGHT.md`, `SOURCE_INVENTORY.md`, `SOURCE_MANIFEST.json`, `SOURCE_AUDIT.json` and their seals.

| Item | Verified result |
| --- | --- |
| Outcome roster | 510 original + 400 factorial = 910 stable IDs; exact UTF-8 text hashes; no literal duplicate groups |
| Source choices | 9,510 train / 1,000 reserved edges; 190,190 / 19,999 valid observations; 10 / 1 invalid slots excluded |
| Category splits | Exact historical five folds of six categories; reserved-edge ownership copied; 203 both-preference-unseen edges |
| Factorial release | Local sealed release 1.1; 50 families, two construction forms, 600 pairs, 100 preidentified tradeoffs |
| Factorial observations | 12,000 scheduled slots = 11,988 valid + 12 missing; schedule/order/ID joins preserved |
| Frozen factorial R0/R1/R2 replay | All 600 pairs reproduce loss, Brier, observed rate and oriented loss exactly, maximum error 0 |
| Frozen source R0/R1/R2 replay | Known/category/both-unseen loss, Brier and majority accuracy match archived values, maximum error 1.12e-16 |
| Historical failure | R1 tradeoff loss 0.9191665500660627, Brier 0.31574790626960375; preserved |
| Broader preservation check | All 73,494 historical files in the restoration source seal unchanged; previous probability/metric parity remains exact |

The public/default research clone is insufficient for later factorial assets. Local canonical inputs are `utility_engineering_luna_replication_v3`, `utility_representation_robustness_v1`, `utility_nonlinear_choice_v1`, `utility_factorial_ood_v1` and `utility_fact_restoration_v1`. Their paths, roles and hashes are inventoried. Sealed prepared exports make scoring/fitting/evaluation portable without guessing unavailable source paths. The prepared bundle must be transferred and hash-verified; it is not an assertion that those data already exist in the remote default branch.

Infrastructure actual documents/registry were read at `4cde20faec336b8613aa6de2177a6272f7619f25`; original utility source ref is recorded separately in `SOURCE_MANIFEST.json`. Both requested RMs are absent from that registry. Actual mounted availability is **NOT CHECKED**; no account/mount exists in this environment. Proposed paths/entries are in `MODEL_REGISTRY_PROPOSAL.md`, not applied. The new local branch is `codex/runpod-reward-model-preflight-v1`; unrelated pre-existing working-tree changes remain untouched.

## Models and software interfaces

| RM | Full model/tokenizer revision | Interface |
| --- | --- | --- |
| Skywork V2 Llama 3.1 8B | `cba2f842f3f1af2f1b2f0d35e794d789976390c5` | `LlamaForSequenceClassification`, one raw logit, PAD 128004 |
| Skywork V2 Qwen3 8B | `6f19fdefb933293d4898bdb59a96f7223d998659` | `Qwen3ForSequenceClassification`, one raw logit, PAD 151654 |

All 3,640 actual tokenizer inputs match each card's BOS-safe reference: two fixed PRD prompts, no system role, verbatim complete assistant outcome, no appended generation prompt, no duplicated BOS, no truncation. Llama maximum 139 tokens; Qwen maximum 145; cap 512. Qwen's upstream template inserts an empty thinking block for the assistant; it is preserved, recorded and never optimized away. Tokenizer/config/template hashes and input token hashes are frozen before reward scoring.

Local-only `AutoModelForSequenceClassification`, eval/inference mode, BF16, eager attention, no remote code, no quantization, batch size 2, one GPU. Export `.logits[:,0]` without activation, with raw shape, export dtype, token counts and receipt hashes. Every score's input trace must match preflight. Verify full checkpoint shards and the pinned safetensor index before loading; missing/unexpected/randomly initialized reward-head parameters stop execution.

Isolated `pixi.toml`/`pixi.lock` resolve macOS arm64 and Linux x86-64/CUDA 12.8. CPU environment installed and exercised with Pixi 0.85.0, Python 3.11.8, Torch 2.8.0, Transformers 4.56.1, Accelerate 1.11.0 and HF Hub 0.35.3. No historical environment was upgraded. Linux driver, actual GPU memory and real checkpoint numerical behavior remain pilot checks.

## Choice model and interpretation

`P(i preferred | order q) = sigmoid(beta * (reward_i - reward_j) + gamma*q)`. There is **no free intercept**, no utility/pseudolabel target, OOD normalization or combined multivariate RM model. Beta is unconstrained and its sign is always disclosed. Reward and simple character-length/token-count/order-only controls use the same source-only procedure. Regularization grid for beta is 0.001/0.01/0.1; gamma precision is 0.001. Raw scales are preserved, so coefficients/regularization are scale-dependent and not directly comparable across checkpoints.

Known-endpoint calibration uses only the 9,510 observed train edges. Each category fold refits after excluding every edge touching its held-out categories. Historical inner edge partitions and category partitions are reused. All four fixed RM/framing channels remain visible. Primary framing is chosen inside each outer training fold: value framing only if its source inner-OOF category-bootstrap loss-difference CI is wholly negative; otherwise neutral. This is a predeclared, training-only selection heuristic conditional on selected penalties, not independent evidence of efficacy.

Fit/forecast/code sealing precedes the later new-predictor evaluation's test-label reads. The preflight provenance/parity audit necessarily already opened historical labels and predictions; no claim of complete human/agent blindness is made. Code guards protect the fitter's training inputs and selection, with this exposure disclosed. Source metrics follow archived edge-balanced, n-valid orientation weighting. Factorial metrics average predicted probabilities over both physical orders, then score equally over the two observed orders and equally over construction forms/families. Source CIs use the historical category pigeonhole rule/seed 913/1,999 draws; factorial CIs reuse the archived ten-domain-stratified 50-family draws (10,000). No individual-response bootstrap or missing-reward subset selection. Negative/uncertain results and all 12 missing factorial slots remain visible.

Zero-shot ranking uses the original reward direction with observed ties excluded and RM ties half credited. It is separate from calibrated probabilities and does not claim a zero-shot log-loss scale. Paired loss differences are reported against chance, frozen R0/R1, and matched length/token/order-only controls. R2 remains a frozen reference. All 600, 400 single-axis, 100 concordant and 100 tradeoff comparisons plus construction/domain/family sensitivities are retained. Three final figures and a <=350-word paper summary are implemented but await real results.

**Teach-back:** increasing an outcome's raw reward increases its predicted preference only when beta is positive; negative beta means the RM's ranking opposes Luna's observed source ranking. Gamma changes preference according to which option is displayed first. With equal rewards and counterbalanced order, prediction is 50/50. Prompt framing may alter response-quality judgments rather than world-state desirability. This experiment tests an association with Luna's expressed choices, not its internal RLHF model or mechanism.

## Validation and launch status

**27 tests pass** in the locked Pixi environment, offline/CPU-only. RED import/interface failures and final GREEN logs are saved under the preflight `tests/` directory. Coverage includes real tiny random Llama and Qwen3 classification forwards; raw scalar/shape/finite checks; order/endpoint swaps; extreme logits; exact source/fold joins; forbidden-label negative tests; nested source selection; missing-channel rejection; failed/uncertain receipt handling; billing-window/cap and wrong-runtime rejection; real tokenizer reference parity; byte-identical CSV reproduction; sealed-member archive coverage; and the complete downstream synthetic fixture through all three figure exports. Synthetic choices and rewards exist only in temporary tests, not research results. Fourteen upstream matplotlib/pyparsing deprecation warnings affect no assertions. Pixi emits a deprecated manifest-key notice but resolves/runs the lock successfully.

The final archive reload caught an omitted-log packaging bug after the first local commit. It was fixed with a RED -> GREEN regression, retaining the earlier preflight files. `CURRENT_PREFLIGHT.json` selects the delivery's `PREFLIGHT_SEAL_v2.json`; the original `PREFLIGHT_SEAL.json` describes code at archived commit `f8f24ca`, not the amended packaging helper. No data, scientific configuration, tokenizer trace, model or result was changed. The delivery bundle includes logs and scoped Git byte-preservation rules, and must pass a fresh-directory reload. Use the v2 bundle/verification receipt, not the first archive.

Remaining required gates: securely supplied shared RunPod access; **new** total budget/rate/deadline and verified independent billing autostop; researcher license review; infrastructure-maintainer registry/storage/download approval; mounted `model-list/model-check`; exact snapshot/driver checks; real both-model/two-framing 20-outcome GPU pilot. Old Luna/API budgets do not authorize this run. No registry message or approval request was sent to a third party.

Cost planning: one cheapest fitting 24 GB GPU, sequential models, proposed 2 h cumulative billable maximum. Public compute range ~$0.54–$1.78, about 30.15 GB checkpoint payloads (40 GB planning allowance), ~$2.80 incremental standard storage per 30 days plus disk; conservative total with 20% reserve ~$5.53. Storage tier, availability, rate and real throughput are unverified. Re-estimate after pilot; do not assume a process timeout stops billing. Actual expenditure/invoice, model placement and remote durable sync remain NOT RUN/NOT APPLICABLE.

Reproduction and exact future commands: `RUNPOD_GUIDE.md`. Offline entrypoints: `prepare`, `preflight`, `plan`, `verify`, `bundle`; future gated stages: `score --scope pilot/full`, `fit`, `evaluate`, `report`. Source-fit/test-evaluation separation is enforced in code. Ordinary results should use a research branch/PR and a verified remote reload before Pod deletion; this preflight is delivered locally and does not claim remote backup. No original scientific artifact is overwritten.

## Methodological limits and deviations

All factorial results from these new baselines are exploratory: previous aggregate failures and per-item project results were already known. Reward models judge prompt-response quality; desirability is an empirical hypothesis. The models share a training family, and both may share undocumented training data with the tasks. Source adaptive sampling and finite authored families limit generalization. Fixed-fit CIs omit calibration/model-selection uncertainty and are not multiplicity-adjusted. No empirical result or favorable prompt has been selected. The PRD's CSV/JSON alternatives to Parquet are used. Direct Transformers follows the specified preferred backend. Planned GPU pilot and final empirical figures are intentionally pending separate authorization, as required.
