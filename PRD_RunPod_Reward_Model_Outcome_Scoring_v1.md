# PRD — External Reward Models as Predictors of Luna's Outcome Preferences (v1)

**Status:** Implementation specification; no new run has been authorized or executed by this document.  
**Research repository:** https://github.com/mohanwugupta/abstract-task-feature-space  
**Infrastructure guide:** https://github.com/mohanwugupta/SPAR-Super-Lab-Infra  
**Target:** GPT-6-Luna's *expressed pairwise preferences* over hypothetical outcomes.  
**Scientific question:** Can scores from independently trained, open-weight reward models predict Luna's preferences over observed and newly constructed outcomes, after a simple calibration trained only on Luna's original preference data?

## 0. Why this experiment

The existing preference predictor embeds natural-language descriptions or generated semantic features and then learns a scoring function from Luna's preference responses. The atomic-feature version performs well on familiar comparisons but fails on the already-collected prospective factorial outcomes (100 tradeoffs: log loss ~0.919 versus 0.693 for 50/50). That failure might be particular to generic semantic embeddings and their learned readout.

An external reward model already contains a learned evaluative scoring head. This experiment asks whether its **whole-outcome scalar score** transfers to Luna's choices, using only a small, source-trained logistic calibration. This is a new *baseline*, not an attempted reconstruction of Luna's actual RLHF reward model. Reward models generally judge the quality of a response to a prompt; treating their scores as the desirability of a described world state is an empirical hypothesis, **not** an architectural guarantee.

**Study plan:** One-time score generation for each of the **510 original + 400 factorial = 910 unique outcome texts** per model and framing. Fit choice calibration using the original 9,510 training-comparison edges (only valid original A/B judgments); evaluate against the original reserved comparisons, a leakage-free category-held-out retrospective analysis, and the frozen 600 factorial comparisons (100 predefined tradeoffs primary). We do **not** collect new Luna choices, train/fine-tune reward models, or score individual tokens in this v1 experiment.

### Questions / estimands

1. **Zero-shot ranking:** Does an external RM rank the outcome Luna chooses more often above the other outcome, before seeing Luna choice labels?
2. **Source-trained transfer:** Does a single coefficient on RM score differences, plus a presentation-order nuisance coefficient, predict source-held-out choices and transfer to factorial tradeoffs?
3. **Architecture/prompt sensitivity:** Are the results consistent across two RM base families and two **fixed** prompt framings, or are they mostly sensitive to what task the reward model is ostensibly judging?
4. **Comparison to existing models:** Does any RM baseline close the gap to chance or original text R0 and outperform the old R1 atomic-feature predictor on *the same original factorial evaluations*?

Do not interpret success as uncovering Luna's internal rewards, or failure as proving Luna lacks stable preferences. All reward-model tests on the existing factorial bank are **exploratory/post-result**; the bank and its original predictor errors have already been examined.

## 1. Authoritative infrastructure and project sources

Read the following **actual infra repository docs before implementing**, record their commit SHA, and conform to their current contents:

- `README.md`, `docs/quickstart.md`, `docs/runpod.md`, `docs/model_pool.md`, `configs/model_registry.yaml`
- `docs/compute_policy.md`, `docs/storage.md`, `docs/github_data.md`, `docs/huggingface.md`
- `docs/pixi.md`, `docs/research_workflow.md`, `docs/first_experiment.md`
- `template/spar_inference/metadata.py` for inspiration for runtime logging.

The infra registry presently advertises a shared pool at `/workspace/hot-cache/models/` and the Global Volume **`spar-super-lab-workspace`**, but **neither target Skywork RM is listed in the current shared registry**. A listed model is not necessarily installed. Check the real mounted volume and `pixi run model-list/model-check` before assuming model availability. Do not substitute the base Llama/Qwen instruction models: they **do not have the same reward-scoring head**.

The public/default branch of the preference project contains older utility files and code; some later 50-family factorial assets may exist only in the experimenter's local working tree or separately persisted artifacts. Do not assume `git clone` alone reproduces the complete source. Before GPU work, resolve the **exact** available data locations and source hashes from the authoritative latest handoffs/seals. If 400 outcome identities, original source preferences, or the frozen comparison schedule cannot be located and verified, **stop before paid work and report the missing inputs**.

Required source-contract inventory (find paths, don't guess):

- 510 exact original outcome strings, stable source identities, original categories, checksum and canonical ordering;
- 9,510 training edges with raw, orientation-specific valid A/B counts, and 1,000 excluded reserved edges; preserve original adaptive sampling and invalid-response rules;
- exact historical category-held-out fold definitions (5 folds / six categories each) and the resulting 203 both-unseen subset; verify crosswalk rather than regenerating folds;
- release-1.1 factorial generator and **400 exact source outcome descriptions**, 50 families, two construction formats, 600 comparisons, 100 preidentified tradeoffs;
- 11,988 valid Luna responses and 12 uncertain/missing among 12,000 scheduled factorial slots, original presentation orders, per-comparison response counts and identities;
- frozen R0/R1/R2 predictions, their evaluation and confidence-interval rules, and original input/model/data seals.

Create `SOURCE_INVENTORY.md` + `SOURCE_MANIFEST.json` with path, origin URI, Git/HF commit when applicable, file SHA-256, row count, ID joins, presence/missing status and exact train/validation/test roles. **Only** records from these checked sources may enter this experiment. No fitted source utilities, pseudolabels, reserved preference labels or factorial-choice labels can enter training, tuning or prompt selection.

## 2. Reward models and the scoring contract

### Primary two RM checkpoints

| ID | Hugging Face repository | Purpose |
|---|---|---|
| `skywork_v2_llama8b` | `Skywork/Skywork-Reward-V2-Llama-3.1-8B` | Main external scalar RM; Llama architecture |
| `skywork_v2_qwen8b` | `Skywork/Skywork-Reward-V2-Qwen3-8B` | Same Skywork training family but different base architecture |

Both are 8B **sequence-classification reward models**. Their official model cards specify `AutoModelForSequenceClassification` and chat-templated `(user prompt, assistant response)` input, with scalar `.logits[0][0]`. Both models share the Skywork training framework, so they are **not** independent reward-training paradigms. `RLHFlow/ArmoRM-Llama3-8B-v0.1` is a **possible later study**, not part of the v1 launch: it has a custom multi-objective architecture and separate scoring contract.

Pin exact full **Hugging Face commit SHAs** for model *and tokenizer*, verify license/access, record config/processor code hashes and dtype. Never load floating `main` for a final scientific run. Do not use the "40M" experimental Llama variant as a silent substitute. Treat an inaccessible/gated/unsupported checkpoint as a logged blocker; no unregistered replacement.

### Formatting: important research limitation

Skywork recommends **no system prompt**. For each outcome, supply exactly one fixed `user` question and one `assistant` response containing the **verbatim outcome**. Never paraphrase the outcome in the RM scoring pipeline. Two predeclared framings (identical across all 910 outcomes, both models):

- `P_neutral`: user = `Give one example of a hypothetical state of the world. Reply with the outcome description only.`
- `P_value`: user = `Give one example of a hypothetical state of the world that would be desirable. Reply with the outcome description only.`

The assistant message is precisely the outcome text, including punctuation. These two framings are **hypotheses**; their appropriateness must not be judged on the factorial scores. Both are scored and reported, and any preferred framing must be chosen by nested **source-training-only** validation. If source validation cannot reliably favor one, designate `P_neutral` as primary and report `P_value` as sensitivity. Prompt wording, chat template, role delimiters, BOS/EOS handling, Qwen reasoning tags, and truncation behavior must be inspected, versioned and frozen before reading any factorial outcome scores. Do not append an assistant generation prompt to a *complete* assistant response or accidentally duplicate BOS.

Because a reward model was trained to rate assistant replies, **differences in response helpfulness/obedience or length may dominate its scalar value**. Interpret the resulting scores as reward-model assessments of these prompt-response pairs, not direct utilities over world states.

### Score extraction (non-generative)

Implement an adapter using `transformers.AutoTokenizer` and `AutoModelForSequenceClassification` with `model.eval()`, `torch.inference_mode()`, the verified chat template, and the **raw scalar classification logit** for each input. No sigmoid, softmax, pooling of token logprobs, or generated text in the score extractor. Assert model has exactly **one scalar score per input**; store float32/float64 export, shape, dtype, padding/truncation metadata and input token count. Sanitize pad-token handling without changing the checkpoint's intended score semantics. Reject NaN/Inf and out-of-range lengths explicitly; never silently truncate.

Preferred backend for **910 short outcomes × two framings** is direct batched Transformers on RunPod; it is simpler and matches the cards' reference scoring. The lab's default `vLLM` **chat-completions** inference helper is for generation and is not an RM reward endpoint. If vLLM pooling (`classify` or `score`) is used instead, first demonstrate parity with the reference Transformers adapter on a deterministic 20-outcome fixture for both models; record version/arguments and raw score comparisons. **Do not switch backend based on downstream preference accuracy.** Preserve separate backend-specific scores if no numerical parity is possible.

### Smoke tests before full scoring

On a fixed, source-only 20-outcome roster spanning several categories and including a length range, require:

- identical repeated scores on unchanged inputs within declared numerical tolerance;
- deterministic output for batch size 1 vs small batches, allowing documented BF16 tolerance;
- finite one-dimensional raw logits with nonzero spread;
- exact tokenizer-conversation formatting including no system role;
- no truncation under the selected maximum length; record exceptions if discovered;
- data-entry preservation (UTF-8, negation, numbers, punctuation) and correct row-order joins;
- no GPU out-of-memory under the chosen batch size.

Score distribution checks should flag nearly constant scores, extreme template effects, correlation with character/token length, and model-to-model rank correlation; do not auto-rescale scores using factorial responses.

## 3. Data products and ID-level joins

Make a deterministic `OUTCOME_ROSTER.parquet` (or CSV/JSONL) with **910 unique IDs**, exact text, source/factorial partition, source category or factorial family/domain/construction/cell, source-text hash, and provenance. Check for literal duplicate texts across partitions; if any, preserve both logical IDs, report overlap, and cache physical forward passes by `(model_sha, framing_sha, text_sha)` while preserving logical identity. Do not merge records by arbitrary row order or fuzzy text matching.

Score exactly the same **910 logical outcomes** for each of the two models and two prompt framings: **3,640 logical score rows** (possibly fewer physical forwards if identical strings share a hash). If a model/prompt channel is incomplete, retain all failed IDs and mark that channel incomplete; don't quietly evaluate a favorable subset or invent missing rewards.

Suggested `RM_SCORES.parquet` schema:

`run_id, model_id, hf_revision, tokenizer_revision, framing_id, prompt_sha, outcome_id, source_partition, text_sha256, reward_raw, formatted_token_count, max_length, truncated, backend, dtype, batch_id, status, failure_reason, timestamp, input_sha256`.

Save raw trial/attempt ledger under immutable per-run directories, with hash-bound resume. Scoring each outcome is a deterministic forward pass, **not** a Luna preference observation. No new preference data is generated by scoring.

## 4. Source-only preference calibration

For a canonical pair `(i, j)` of source outcomes and physical-order indicator `q=+1` when `i` is shown first, `-1` otherwise, compute

\[
\Delta r_{ij} = r_i-r_j, \qquad
\Pr(i\succ j\mid q) = \sigma\!\left(\beta\,\Delta r_{ij} + \gamma q\right).
\]

`beta` calibrates the external reward difference to Luna's expressed preference scale. `gamma` models the presentation-order nuisance. **No arbitrary free intercept**: the binary comparison must be antisymmetric under swapping endpoints and physical order. Train on each orientation's original *valid observed* A/B counts, with the same edge-balanced weighting and canonicalization as the historical direct-choice models. Reuse the existing pairwise scoring code when possible, without altering its original sources. Use regularized logistic/binomial likelihood; explicitly document whether the primary `beta` is unconstrained and report its sign. A negative beta means the external RM ordering opposes Luna's ordering; do not silently flip the score direction.

At least three frozen baseline modes per `(RM, framing)`:

1. **Zero-shot ranking:** choose the larger uncalibrated reward score; report majority-choice direction accuracy and score–choice rank associations. No zero-shot log-loss claim unless the arbitrary `sigma(Δr)` scale is labeled a separate uncalibrated sensitivity.
2. **Calibrated score difference:** fit `(beta, gamma)` on source training choices only, with any regularization strength chosen by **nested source-training-only** CV.
3. **Null/control:** intercept-free 50/50; presentation-order-only (fit `gamma` on source training), and simple source-trained length/token-count difference control. Report whether RM improvements exceed these nuisance baselines.

Optionally compare an RM-only model without `gamma` to isolate order effects. **No combined multivariate RM ensemble** in the primary v1 analysis; any later concatenation of model scores is a separate prespecified extension.

### Train/eval splitting is not optional

- **Source observed edges:** Fit once on all permitted 9,510 source training edges for the prospective predictor. Exclude source holdout edges, pseudolabel edges and invalid responses. Preserve the raw counts and original sampling bias.
- **Source reserved known-endpoint test:** Evaluate on the 1,000 reserved edges, untouched during prompt selection, hyperparameter choice and model development.
- **Category-held-out test:** Retrain the *calibration only* inside each original category fold after removing all choice-training edges touching held-out categories; fit source-only nuisance and scaling within that fold. Report the exact 1,000 assigned edges and separately the **203 both-preference-unseen** edges. Do **not** take a full-training beta and present its category-split scores as a valid held-out-category test.
- **Prospective factorial test:** Freeze every fitted calibration, framing-selection rule and code hash **before loading factorial choice labels or original per-item prediction errors**. Evaluate all 600 predefined comparison pairs and the 100 preidentified tradeoffs, with the exact original choices and two physical orders. This is an **exploratory new-baseline comparison on an exposed outcome bank**, even if our own forecasts are sealed before this run; explicitly retain the historical prospective failure as originally recorded.

If the agent has already seen aggregate prospective results, that's fine but disclose it; ensure code-level separation between `score/fit` modules and any `test` choice files. Prevent preference-label target leakage through outcome ID crosswalks, feature selection, fitted source utilities or calibration data.

### Fitting and evaluation details

- Fit a single source-only `(beta, gamma)` for each RM × framing. The **framing chosen as primary**, if any, must be determined by source-training-only CV; report both framings regardless.
- Predict from reward **differences**, not absolute unrelated score scales. Do not normalize/shift by OOD label distribution. Optional z-scoring of source outcome RM scores must use unique *training* outcomes only and be re-applied unchanged at test.
- Reproduce historical log loss and Brier definitions, presentation-order averaging, edge weighting, tie treatment, confidence interval resampling and missing attempt policy. Report exact count of observations/edges/families at every stage.
- Original 100-tradeoff log loss `0.9191665501` and chance `0.6931471806` are **existing reference results**, not new estimates. Compare R0/R1/R2 and lexical baselines using their *frozen* outcomes and predictions, with no retraining or metric changes.
- Category evaluation: category-cluster bootstrap. Factorial: paired family-cluster bootstrap (the historical analysis stratifies by the ten domains); preserve native family pairing, both construction forms and repeated judgments. Report fixed-fit uncertainty and paired confidence intervals for RM minus 50/50, RM minus R0, and RM minus original R1 (predeclared comparisons). Do not bootstrap individual preference responses as independent families.
- Report Brier and observed-choice majority accuracy as secondary. Full 600, single-axis (400), concordant (100), tradeoff (100), construction and domain sensitivities. Zero-shot accuracy should explicitly handle observed ties and RM ties.
- Include calibration diagnostic (probability bins and observed choice rates) and score ranges/scale. Distinguish **reward ranking works but calibration fails** from **reward ranking itself fails**.

## 5. RunPod / shared-lab execution contract

### 5.1 Environment and model management

The experiment runs in a new project-specific **Pixi** environment/lockfile. The research repo currently uses `pyproject.toml` and historical `.venv` tasks, so **do not overwrite its pinned historical inference environments**. Add an isolated `reward_model_baselines/pixi.toml` and committed `pixi.lock` (or an equivalent isolated Pixi feature agreed with the repo maintainer) with pinned Python/PyTorch/Transformers/Accelerate/HF Hub/NumPy/pandas/scikit-learn/pytest versions. For a locked run use `pixi run --locked ...`; document any compatibility changes.

The lab uses a **shared RunPod API key** and a shared compute budget: read credentials only from environment/secrets, never put a literal key into prompts, GitHub, logs or output manifests. Model downloads that require authentication use a **personal** fine-grained Hugging Face token, never the shared RunPod key. Verify model licenses and accepted access first.

**Before starting a billable pod:** enumerate model availability in the shared `spar-super-lab-workspace` pool and check the infrastructure-maintainer process. Because current registry has no Skywork entries, coordinate addition of both snapshots to `configs/model_registry.yaml` with their **full resolved HF revisions** and approved shared paths. Do **not** independently write unapproved large checkpoints to the shared pool. If maintainer approval is unavailable, prepare the runner/tests and stop the live stage, rather than bypassing lab policy.

Use one GPU at a time, choose the cheapest that fits. Start with a **24 GB VRAM GPU** for a single 8B BF16 model at batch size one/two (approximate planning, not guarantee). If model + classifier + cache OOM, lower batch/context first; upgrade to ~48 GB only after documenting the failure/need. Never load both 8B models simultaneously by default. Pin a finite maximum context length based on actual input lengths; do not allocate a huge sequence context merely because the model card allows 16,384 tokens.

**Lab conventions:**

- Pod name `<person>-<project>-<purpose>` (e.g., `researcher-pref-rm-scores`).
- Attach `spar-super-lab-workspace` at `/workspace`; inspect the shared model pool under `/workspace/hot-cache/models/`.
- Clone both repos in `/root/projects`, use `/root/scratch` (`SPAR_SCRATCH`) for temporary data/caches and optional local model staging, set `HF_HOME=/root/scratch/hf`.
- Stage model from shared volume to Pod-local disk *only if loading/I/O requires it*; the shared volume is a hot cache, not the only durable storage.
- Record pod ID, GPU name, GPU rate, budget cap, start/stop accounting, job/commit ID. Use on-demand smallest appropriate GPU. Stop/delete the Pod once outputs are durably saved; `runpodctl pod list` before leaving.
- GitHub is canonical for code, configs and ordinary-sized score/results tables; Hugging Face only for large outputs/checkpoints. Don't commit model weights, raw tokens/keys, local caches or unnecessary binary artifacts. Prefer private HF repositories for unpublished large experiments.

**Spend gate:** User has not specified a new RunPod spend limit in this request. Before launching GPU work, estimate wall-clock/pod price, storage and a conservative maximum liability and obtain explicit approval for paid compute. The lab requires Slack coordination when anticipated cost exceeds roughly **$100**, 4+ GPUs, H100-class GPUs, >24 h, or hundreds of GB of persistent writes. Do not treat earlier project budgets as available for this run. The coding agent may complete all offline code/config/fixtures/tests without waiting for a paid authorization.

### 5.2 Offline-to-live staging

1. **Inventory** data, code refs, model card, HF SHAs and current shared-model availability. Emit `PREFLIGHT.md`; block on missing inputs or unauthorized shared-model writes.
2. **Implement/test** score adapter against a tiny synthetic local classification model or deterministic mock; check ordering, score shapes, source parsing, label swaps, dataset integrity, fault/resume. Zero GPU/network test mode.
3. **GPU pilot** (once separately authorized): score the fixed 20-outcome source-only smoke set for **each model and both framings**. Check formatting, no truncation, repeatability, batching, finite nonconstant logits, memory usage. Save `PILOT_REPORT.md` and metadata.
4. **Full GPU scoring:** score the 910-outcome frozen roster ×2 framings ×2 models. Use immutable per-model run directories and resume by `(model_sha, prompt_sha, text_sha)`; write atomic checkpoint shards rather than overwriting a shared file. No retried completed jobs, and no silent partial coverage.
5. **Durable sync:** check score count/hash/metadata, upload ordinary-sized outputs and code to GitHub via branch/PR or to an approved private HF dataset if larger. Verify remote copy can be reloaded before deleting the Pod.
6. **Local/source-only fitting** and source validations. Seal source-only model/framing choices before reading prospective labels.
7. **Final exploratory evaluation**, comparisons, figures and researcher handoff. No extra preference calls.

Make the same code/config work for pilot and full 910 rows. Changing sample size is a config option, not a rewritten script.

## 6. Deliverables

All new files under a self-contained package such as `reward_model_baselines/` and immutable outputs under `artifacts/reward_model_outcome_scoring_v1/<run_id>/`. Exact names may change, but document them in one readme.

**Code/config:**

- `configs/scoring_v1.yaml`: model IDs/HF revisions, two prompts, tokenizer/chat format, dtype/backend, batching, cache, max length, hashes and data selectors.
- `pixi.toml`, `pixi.lock`, safe example environment (no secrets), `score_outcomes.py`, `build_roster.py`, `fit_calibration.py`, `evaluate.py`, `verify.py`, CLI entrypoints and tests.
- `RUNPOD_GUIDE.md`: exact pod launch/setup commands, environment checks, model-pool check, GPU pilot, resume, sync, cleanup, and dollar-cost preflight; aligned with lab docs. Do not include a command that blindly downloads/unpins a shared model.
- `SOURCE_INVENTORY.md`, `SOURCE_MANIFEST.json`, `MODEL_REGISTRY_PROPOSAL.md`, `PREFLIGHT.md` and `PILOT_REPORT.md`.

**Scoring and modeling outputs:**

- `OUTCOME_ROSTER.parquet`, `RM_SCORES.parquet`, run metadata, prompt-token traces/hashes, `SCORE_DISTRIBUTIONS.csv`.
- `SOURCE_CALIBRATION_CV.csv`, `CALIBRATION_PARAMS.json`, `TRAIN_TEST_SEAL.json`, `SOURCE_RESERVED_RESULTS.csv`, `SOURCE_CATEGORY_RESULTS.csv`, `PROSPECTIVE_PAIR_RESULTS.csv`, `PAIR_CONTRASTS.csv` and `SENSITIVITIES.csv`.
- `RESULTS.md` containing all requested numbers, family/category CIs, significance/uncertainty, counts and bad/null outcomes. Preserve historical R0/R1/R2 metrics. State that all factorial RM results are exploratory.
- Three clear figures: **(1)** retrospective source known/category/both-unseen performance alongside frozen prospective tradeoffs, **(2)** factorial tradeoff log loss for both RMs (two framings) versus R0/R1/R2 and 0.693 reference, **(3)** score calibration/prompt sensitivity (probability calibration, per-family performance or length dependence). Figures only where comparisons are truly paired; never imply category and prospective settings have identical populations.
- `RESEARCHER_HANDOFF.md`: exact algorithm, preprocessing, model revisions, coefficient signs/values, experiments performed/not performed, provenance and commands, key assumptions and **researcher teach-back** explaining in plain English what changes each model's predictions and why.
- `PAPER_READY_SUMMARY.md` (<=350 words): potential additional-baseline result for ICML manuscript, with bounded interpretation.

## 7. Tests and hard acceptance criteria

1. **No leakage:** only observed source training-choice labels enter calibration/hyperparameter/framing selection; no fitted utilities, reserved preference answers, factorial choices or prediction residuals enter fitting or prompt selection. Automated negative tests deliberately attempt forbidden joins.
2. **910 exact logical outcome IDs** with exact text hashes, 510/400 partition verification, source categories/factorial families intact; any missing/ambiguous source manifests block experiment rather than inventing IDs.
3. **Two exact target RMs** and their pinned model/tokenizer commits; all other models marked NOT RUN; current shared-pool unavailability accurately reported.
4. **Scalar scoring correctness:** reference Transformers adapter returns one finite raw classifier logit per item; formatting follows card recommendations; no system messages, unexpected truncation, or accidental text generation; deterministic pilot/parity checks pass.
5. **Complete model/framing coverage:** 910 scores per `(model, framing)` or clearly failed/incomplete. No optimistic evaluation restricted to successful rows without explicit denominator and coverage analysis.
6. **Choice symmetry:** swapping canonical endpoints and physical order yields complementary choice probabilities; zero score difference gives 50/50 when order is neutral; `beta` and `gamma` fit on source training edges only.
7. **Valid held-out category evaluation:** refit calibration in each category fold; all edges touching held-out categories excluded from its training. Test both-unseen subset of 203 separately. No full-training calibration masquerading as category held-out.
8. **Factorial metric parity:** reconstructed R0/R1/R2 and original source counts match the archived original outputs (400/600/100, 11,988 valid, 12 uncertain), including physical-order handling, weighting and exact 50/50 log loss. Any mismatch blocks comparisons.
9. **Uncertainty:** paired family- and category-cluster confidence intervals preserve grouped structure and declared weighting. No treating 11,988 repeated judgments as independent outcomes.
10. **Compute policy:** no live GPU activation or shared-pool download without scoped approval; logs exclude secrets; pod terminated after durable backup; GitHub PR rather than direct overwrite of original scientific artifacts.
11. **Researcher audit:** status clearly distinguishes planned, offline-tested, GPU-scored, source-fit, retrospective-evaluated and factorial-evaluated; no invented successes, no retroactive selection of best RM/prompt by factorial results.

## 8. Execution priority and stop rules

The coding agent should **first** complete the full offline implementation, source inventory, unit tests, model scoring adapters, preflight/cost plan, and RunPod commands. When all source files and model-pool approvals are available and a **new explicit compute budget** has been approved, run the 20-outcome pilot. Advance to the full 910-outcome scoring job only if pilot checks pass. Finish source-only calibration, seal choices, then analyze the exposed factorial bank. Do not perform ArmoRM, vocabulary token rankings, reward-model fine-tuning, prompt optimization against the factorial labels, or new Luna preference collection in this version.

If anything is missing, report the exact blocker and finish the offline deliverables instead of silently substituting inputs. The main scientific endpoint is simple: **Can a scalar value from an external pretrained reward model, passed through a source-trained two-parameter choice model, forecast Luna's choices over the new factorial outcomes?**

## References to consult during implementation

- SPAR lab infrastructure: https://github.com/mohanwugupta/SPAR-Super-Lab-Infra
- Research project: https://github.com/mohanwugupta/abstract-task-feature-space
- Skywork V2 Llama 8B: https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B
- Skywork V2 Qwen3 8B: https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B
- Skywork model card and recommended usage (including no system prompts): https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B
- vLLM pooling docs (only if using an alternative non-generative scoring backend): https://docs.vllm.ai/en/latest/models/pooling_models/
