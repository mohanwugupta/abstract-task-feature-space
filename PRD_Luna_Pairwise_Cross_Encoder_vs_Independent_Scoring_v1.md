# PRD — Luna Preference Prediction: Pairwise Cross-Encoder vs. Independent Outcome Scoring

**Status:** Implementation specification; no experiment has been run under this PRD.  
**Version:** 1.0 — 2026-12-02  
**Research repository:** https://github.com/mohanwugupta/abstract-task-feature-space  
**Infrastructure reference:** https://github.com/mohanwugupta/SPAR-Super-Lab-Infra  
**Target:** GPT-6 Luna's *observed* pairwise choices over hypothetical outcomes  
**Owner:** Research coding agent; researcher reviews gates and results

## 1. Central question and scope

**Question:** Does jointly processing two outcome descriptions improve prediction of Luna's preferences for unfamiliar outcomes, compared with learning a reusable scalar value for each outcome independently?

The study compares exactly **two predictors** trained on the **same Luna source choices** and initialized from the **same pretrained encoder**:

1. **Independent-scoring / bi-encoder (control):** Encode each outcome separately with a shared Transformer and estimate its score. Predict choice from the score difference.
2. **Pairwise cross-encoder (experimental):** Encode the two outcomes together, permitting token-level cross-attention between the descriptions, and predict choice directly.

Both are supervised on Luna's existing observed comparison responses—not LLM judges, generated utilities, reward-model scalar scores, pseudolabels, or new Luna calls. The design isolates the practical value of **joint comparison** as well as possible. It does *not* establish how Luna computes its own preferences.

**Stop after this bounded experiment and its handoff.** Do not add LoRA, external reward-model readouts, explicit-attribute extraction, multiple new backbones, generative LLM judges, ensembles, or new factorial outcomes under this PRD. Do not modify the existing R0/R1/R2 pipelines or their archived forecasts.

### Predeclared expectations, not assumptions

- **H1:** The cross-encoder may outperform the matched independent-scoring control on the **100 predefined factorial tradeoffs**.
- **H2:** Either method may fit familiar outcomes well while struggling when outcome identities and constructions are new.
- **H3:** The independent-scoring constraint may instead generalize better because there are only 510 unique source outcomes, despite thousands of observed comparison edges.

Report negative, positive, and mixed results without changing the planned analysis after viewing factorial labels.

## 2. Data sources and hard integrity gate

Use the already completed Luna/semantic-feature and factorial studies as read-only inputs. The public repository may not contain all newer immutable archives. **Locate exact existing data, code, split manifests and hashes; do not recreate missing outcomes or labels from reports, screenshots, or prior assistant messages.**

Expected populations (verification targets, not file-path guarantees):

| Population | Expected | Purpose |
|---|---:|---|
| Original source outcome roster | 510 outcomes in 30 categories | Supervised training and source validation |
| Original observed training comparisons | 9,510 distinct source edges, possibly multiple valid responses each | Train both models; tune using source-only folds |
| Reserved original comparisons | 1,000 edges | Independent held-out response evaluation; labels never used for training/tuning |
| Frozen factorial outcomes | 400 outcomes, 50 families, 10 domains | New-outcome evaluation only |
| Factorial comparisons | 600 unique pairs: 100 tradeoff, 400 single-axis, 100 concordant | Evaluation only |
| Factorial response counts | 11,988 valid / 12 unresolved from 12,000 scheduled | Evaluate with actual valid denominators |

Historical outputs to locate and reuse for baseline comparisons: frozen R0 original-text, R1 atomic-feature, R2 enriched-prose forecasts; previous reward-model baseline report and frozen source/factorial evaluation definitions. The earlier reward study reports 100 tradeoffs with 1,998 valid judgments, 93 non-tied majorities and seven tied comparisons. **Verify all counts from raw manifests.**

### Data contract

Build an immutable, hashed, ID-joined input manifest:

- `outcomes`: `outcome_id`, exact UTF-8 `description`, `category`, source/factorial membership, stable original order, SHA-256 of description; factorial `family_id`, `domain`, `construction` when present.
- `source_edges`: `pair_id`, canonical `outcome_a_id`, `outcome_b_id`, observed `count_a`, `count_b`, `n_valid`, original training/reserved membership; presentation-order-specific response counts **only if the raw record supports them**.
- `factorial_edges`: canonical IDs, exact predefined contrast class and family/domain/construction identity; evaluation counts stored in a **separate read-locked source** not loaded by training code.
- `splits`: original source training/reserved membership; frozen five-fold category assignment when available; any pre-existing mapping from reserved comparisons to evaluation folds.

Require: no duplicate or edited outcomes; unique pair keys per split; `count_a + count_b == n_valid`; no pseudo-edges; all IDs resolve; source training and reserved comparison IDs disjoint; factorial outcome IDs absent from source training; complete families/contrast classes. Preserve multiple *observed* responses as counts; don't collapse to majority labels.

**Presentation order is a critical audit:** `n_original` and `n_flipped` alone do **not** identify `count_a` by physical order. If per-order preference counts cannot be reconstructed from raw response records, train order-averaged models with `gamma = 0` and note that the comparison is not position-conditioned. Do not infer missing crossed counts. Use the same order treatment for both architectures and all comparable metrics.

**Fail closed** if any required source dataset, hash, label orientation, or evaluation population cannot be established. Emit `audit/MISSING_INPUTS.md` rather than improvising substitute labels or silently changing denominators.

## 3. Matched backbone and model definitions

### Backbone

Use `answerdotai/ModernBERT-base` (149M-parameter pretrained bidirectional encoder) for **both** models. Its HF model card is at https://huggingface.co/answerdotai/ModernBERT-base . Pin the exact Hub commit SHA and tokenizer revision after resolving the checkpoint. Do not initialize from a preference-fine-tuned cross-encoder checkpoint. The two models must start from identical pretrained backbone weights, paired by seed; new scalar heads initialize from recorded seeds.

Implement using PyTorch + Hugging Face Transformers, or a wrapper with equivalent behavior. Standard cross-encoder classification utilities may not directly implement our antisymmetric objective and binomial-count loss; use a small auditable custom trainer if needed. **Do not use vLLM's generative serving path for gradient-based training.** No new Luna API inference is required.

### A. Independent-scoring control

Define a shared encoder `E_theta` and scalar head `u_theta`:

```
h_A = pool(E_theta(tokenize(A)))
h_B = pool(E_theta(tokenize(B)))
s_A = u_theta(h_A)
s_B = u_theta(h_B)
z_ind(A,B) = s_A - s_B
```

All transformer and scalar-head weights are trainable. Identical pooling implementation for both independent outcomes; use the documented first special token representation by default after verifying it is exposed correctly by the selected Transformers version. No outcome-ID embeddings, precomputed Luna utility targets or category-ID inputs.

The independent model enforces a reusable scalar score: for any A and B, choice evidence depends only on `s_A - s_B`.

### B. Joint pairwise cross-encoder

Use the **same encoder architecture and pretrained initialization** with a scalar `g_theta` on a *joint* two-text input, tokenized with the tokenizer's native **pair** API (`text=A, text_pair=B`), not hand-inserted separator strings:

```
t_AB = g_theta(pool(E_theta(tokenize_pair(A, B))))
t_BA = g_theta(pool(E_theta(tokenize_pair(B, A))))
z_cross(A,B) = 0.5 * (t_AB - t_BA)
```

This antisymmetrization enforces `z_cross(B,A) == -z_cross(A,B)` by construction and avoids learning an arbitrary preferred position for the pair in the text sequence. It requires two joint forward passes per comparison and may increase cost; document actual throughput.

**Do not instead use two independent encodings followed by an MLP and call that a cross-encoder.** The defining treatment is cross-attention while the Transformer processes both texts together.

### Position correction (only when supported by source data)

Let `q = +1` when canonical A was displayed first and `q = -1` when canonical A was displayed second. For *either* architecture,

```
z(A,B,q) = z_arch(A,B) + gamma * q
p(A chosen | A,B,q) = sigmoid(z(A,B,q))
```

`gamma` is one learned scalar per fitted model, initialized at zero, using **actual source response counts by position**, not imputed data. Swapping A/B and q must complement `p` exactly (within floating precision). If counts by physical order do not exist, set `gamma=0`; evaluate matching marginal predictions rather than inventing a position effect. Treat model score and display-order component separately in reported diagnostics.

### Sequence handling

Use exact text; no added evaluative prefixes, feature elicitation, synthetic contrasts or rewritten descriptions. Predeclare a joint length cap (initial suggestion `max_length=256`) after a **label-blind token-length audit** of both populations. Use the same cap and consistent truncation policy across architectures. If the audit shows material truncation, raise the cap before any label access or training and document why; do not pick lengths from factorial performance. The independent encoder processes each text once, while the cross-encoder processes the pair under its joint budget. Record actual truncation counts separately and never silently discard trailing consequences.

## 4. Supervised objective and orientation

Train exclusively on **observed** Luna responses for original training edges. For an aggregated comparison where `n_A` prefer canonical A and `n_B` prefer canonical B,

```
p = sigmoid(z(A,B))
loss_edge = -n_A * log(p) - n_B * log(1-p)
```

With physical-order-specific counts, compute that expression **per (edge, q) cell** instead and sum. Normalize the total loss by **the total number of valid judgments in the training set** so learning-rate behavior does not change with label density. Apply regularization through documented optimizer weight decay. Use stable `binary_cross_entropy_with_logits` or equivalent; never round fractional labels or treat each edge as one independent Luna response. Group the two order cells for an edge whenever batch formation allows; edges, not independent response rows, are the basic sampling units.

The model predicts choice probabilities, not Gaussian utility means. No intercept: a free intercept would violate antisymmetric choice consistency. A position term is allowed only under the verified order-count condition.

Tests: known zero-logit -> `p=0.5`; artificial `n_A=16, n_B=4` drives the optimal logit toward `log(4)`; swapping inputs/labels/order leaves loss unchanged; repeated-label weighting equals unrolled binary response likelihood; no source pseudo-edges enter training.

## 5. Split design, model selection, and training plan

### Primary split principle

**The original 9,510 edges are the only pool used to train or choose hyperparameters.** Their 510 outcomes span 30 source categories. Tune against **unseen outcome categories**, not randomly held-out edges whose outcomes remain observed in training.

- Reuse the frozen five-fold category partition of the 30 categories (six held-out categories per fold) if present. Never change category assignments to improve model results.
- For fold `k`, remove from *training* every edge with **either** endpoint in a held-out category. Score excluded source edges for model-selection validation, with explicit one-unseen versus both-unseen counts.
- The original 1,000 reserved comparison labels are **never** used for hyperparameter or epoch selection. Use them only after selected folds and final fits are sealed.
- Reproduce the earlier `1,000 / 203` category-held-out reserved-edge allocation and its exact fold-assignment rule if a manifest exists. If no legitimate assignment is recoverable, document a deterministic source-only allocation rule and predeclare it before accessing reserved labels; do not change the population after seeing results. Preserve **one prediction per reserved comparison**.
- No factorial labels or previously published factorial errors may enter optimization, checkpoint selection, prompt construction, selection of contrast subsets, or architecture revisions.

### Bounded hyperparameter selection

Use the **same prespecified search** for both architectures:

- `learning_rate`: `{1e-5, 3e-5}`
- `epochs`: evaluate end-of-epoch checkpoints `{1,2,3}` within each run
- `weight_decay`: `0.01`
- effective batch size: `16` comparison edges (adjust microbatch / gradient accumulation only to fit VRAM; preserve effective batch and record numerical implications)
- AdamW; linear warmup for `~10%` of optimization steps and linear decay after; use identical policy across architectures
- random seed for source selection runs: `20261202`
- pretrained tokenizer/checkpoint revision fixed; no additional backbones, prompt variants, dropout searches, or broad sweeps

Use 5 category folds × 2 learning rates × 2 architectures, with checkpoints at three epochs: **20 bounded fold-training runs**, not a combinatorial search over unrelated parameters. Select learning rate and epoch per architecture by pooled *judgment-weighted* source-only category-held-out log loss. This is model-selection validation, so report it as such and do not treat it as independent confirmatory evidence.

After selecting each architecture's schedule, make:

1. Five source-category-held-out fitted models (or recover selected checkpoints) for the original **reserved-edge category-generalization evaluation**; each fold train subset excludes all source training edges touching that fold's held-out categories. Use the frozen reserved-edge assignment described above.
2. Three **final** fits per architecture with seeds `[20261202, 20261203, 20261204]` on all 9,510 observed training edges; selected learning rate and epoch fixed. These predict (i) original reserved known-outcome edges and (ii) the factorial bank. Report individual seeds and a predeclared equal-weight **probability average** as the architecture-level summary. Do not ensemble across the *two* architectures.

If preflight predicts unusually high compute cost, provide a budget-adjustment proposal and stop for approval. Do not silently reduce seed count, folds, or the architecture comparison, and do not exceed the approved compute cap.

### Optimization and implementation controls

- Pin seed, deterministic settings where supported, package versions, GPU model, dtype, optimizer, batch/gradient accumulation, tokenizer padding/truncation, pooling, and head initialization.
- Underflow/overflow checks: finite training losses and logits, no NaN gradients. Apply gradient clipping (`max_norm=1.0`) to both models.
- Use BF16 mixed precision only if supported; compute log-loss numerics in FP32. A small CPU or GPU exact forward test is needed for the architecture and antisymmetry, not exact training bit-replay across different GPU kernels.
- Fairness: same source examples, loss, folds, backbone, initialization seed, evaluation, and tuning *opportunities*. Report that the cross-encoder executes two joint passes per comparison and may have different time/memory costs.

## 6. Evaluation and statistical plan

### Primary analysis

**Paired difference in judgment-weighted log loss on 100 predefined factorial tradeoff comparisons**, calculated as:

```
Delta = logloss(cross-encoder) - logloss(independent scorer)
```

Negative values favor the cross-encoder. Evaluate the **three-seed probability average** of each architecture; report the paired difference, both absolute losses, and family-clustered 95% interval. The 100 tradeoff comparisons belong to 50 factorial families. Use the original study's domain-stratified, family-level bootstrap when available (10,000 resamples, same family keys across models) and preserve results conditional on fitted models. Do **not** resample the 1,998 valid tradeoff responses as if independent.

Additionally report for both architectures:

- `logloss` and `Brier`, **lower** is better, both compared to chance `0.693147...` / `0.25`; baseline comparisons use the *same* observed response rows and weighting.
- majority accuracy on **resolved non-tied** pairs with exact denominators; ties excluded from majority accuracy, not probability metrics.
- probability calibration and confidence/entropy summaries, including whether the model avoids overconfident OOD errors.
- per-seed values and seed variation (training variance). Family bootstrap and seed variation quantify different sources of variability and must not be conflated.
- evaluation by independent versus integrated construction, by domain, and by contrast type (descriptive, not multiple new primary tests).

### Evaluation populations

| Population | Role | Reporting |
|---|---|---|
| Original reserved 1,000 known-outcome comparisons | Secondary familiar-identity performance | Final three-seed models; all valid judgments |
| Original reserved comparisons under category-held-out scoring | Source OOD-category diagnostic | Exactly one prediction per pair; one- or both-endpoints unseen; preserve historical fold mapping and **203 both-unseen count if verified** |
| Factorial 100 predefined tradeoffs | **Primary architecture comparison** | Family-clustered paired log-loss difference; chance and R0/R1/R2 reference |
| Factorial 400 single-axis + 100 concordant | Secondary generalization | Same metrics; no selection based on results |
| Full factorial 600 | Secondary summary | All valid judgments; domain/family dependence |

Use the original study's preprocessing and valid-response definitions. For every comparator, verify canonical A/B orientation and physical order before joining probabilities and targets. If existing R0/R1/R2 forecasts use a different conditioning convention, harmonize on the common valid judgment rows with an auditable conversion; otherwise report them in a separate table rather than implying directly comparable values.

This factorial bank has already been studied extensively. **Call all factorial analyses exploratory**, regardless of whether a fit was technically frozen before evaluation. Do not describe this run as a fresh prospective or blinded confirmation. A genuinely new bank would be needed for a confirmatory claim.

### Discriminating interpretation

- Cross-encoder improves meaningfully over matched independent scorer on factorial tradeoffs: joint pairwise processing **may improve predictive generalization** under this training regime. Not proof of pair-dependent utilities or Luna's internal mechanism.
- Independent scorer matches/outperforms cross-encoder: a shared outcome-value constraint may help generalization with limited unique outcome identities; or the cross-encoder may be overfit/mismatched.
- Both fail, while same-item Luna choice repeatability is high: broader difficulty predicting new outcome combinations; still potentially due to distribution/construction shifts, insufficient training coverage, or target-context mismatch.
- Both work on familiar outcomes but fail on factorial: outcome-identity generalization, not optimization failure on training examples, deserves emphasis.

Do not imply that an architecture difference isolates a single causal mechanism. The models differ in input processing, computation and expressive capacity even with the same backbone.

## 7. Offline tests and staged execution gates

### Gate 0 — data and reproducibility audit (no GPU)

- Locate immutable study artifacts and source manifests. Verify all joins and source hashes.
- Produce a read-only source/validation/factorial split ledger and check forbidden ID overlap.
- Audit sequence lengths and decide/lock input length and truncation policy without using labels.
- Verify observed source responses versus pseudolabels and presentation-order support.
- Inspect existing frozen baseline forecast contracts; record any population mismatch.
- Write `PRE_FLIGHT.md` and `analysis_plan.lock.json` before GPU training.

### Gate 1 — synthetic and CPU tests (no paid GPU)

Test deterministic mock examples that confirm:

- exact antisymmetry for both architectures and position term;
- consistent mapping when canonical A/B and physical order flip;
- binomial log-loss correctness with counts;
- a small synthetic preference function is recoverable and predicts held-out synthetic pairs;
- category-held-out edge filtration removes **all** touching edges;
- factorial labels cannot be imported by the optimizer or model-selection process;
- no duplicate or missing predictions, no hash drift, restart/resume is safe;
- both models load an identical backbone initialization and can train a small batch.

### Gate 2 — authorized GPU smoke test

- Use 20 source pairs and a subset of real outcome text; no factorial labels.
- Verify tokenizer pairing, sequence limits, gradients, memory, throughput, checkpoint reload, order symmetry, and deterministic inference.
- Run a small end-to-end test fold. Report projected total runtime and price for the full 20 fold fits plus six final fits.
- Get explicit user/lab authorization before provisioning paid compute or downloading model weights into shared storage.

### Gate 3 — source-only model selection

Run the 20 bounded fold-training fits. Store complete fold predictions, validation losses and selected configuration. Seal source-selection outputs and selected hyperparameters before opening reserved/factorial target labels.

### Gate 4 — final fits and frozen predictions

Train 3 seeds × 2 architectures on all original training edges. Save checksums and model checkpoints. Produce complete predictions for reserved and factorial pairs **before** loading their observed responses into the evaluation process. Confirm no missing/duplicate pairs and invertibility under swapping.

### Gate 5 — analysis and close

Evaluate all three populations, compare architectures and archived baselines, create figures, write a concise researcher handoff and archive reproducibility artifacts. **Close the experiment** whether the result is positive, null, or negative; no further tuning using factorial performance.

## 8. SPAR Super Lab RunPod workflow

Follow the actual repository docs:

- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/quickstart.md
- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/runpod.md
- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/model_pool.md
- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/pixi.md
- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/compute_policy.md
- https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/main/docs/research_workflow.md

- **Compute:** one cheapest sufficient GPU for training; use RunPod for the trained models and GPU work. A 24GB card is a starting candidate for ModernBERT-base with small microbatches, not a guaranteed fit. Measure memory under the antisymmetrized two-pass cross-encoder before fixing the GPU request. Choose GPU from measured memory/throughput rather than simply copying an 8B reward-model configuration.
- **Storage:** attach `spar-super-lab-workspace` where appropriate. Shared checkpoints belong under `/workspace/hot-cache/models/`; check `configs/model_registry.yaml` and existing checkpoint cache **before** downloading. If ModernBERT is not already in the shared pool, coordinate the one-time snapshot and pinned revision with the infra maintainer. No unapproved writes to shared storage.
- **Code:** clone the research project to `/root/projects`; use `/root/scratch` for local fast caches/checkpoint staging; own a reproducible Pixi environment and commit its `pixi.toml` and `pixi.lock` without disrupting existing project environments. Example runnable tasks: `cross-data-audit`, `cross-test`, `cross-smoke`, `cross-select`, `cross-final-fit`, `cross-freeze`, `cross-evaluate`, `cross-report`, `cross-verify`.
- **Checkpoint durability:** model checkpoints may be ML artifacts appropriate for Hugging Face/private durable storage; ordinary reports/metrics/configs fit GitHub. Local Pod disk and the RunPod Global Volume must never be the only permanent copy of scientifically unique outputs.
- **Cost:** record live spend against an approved cap, do not create more than one development Pod without a reason, never touch other researchers' Pods, and persist/checksum outputs before deleting the project Pod. Lab policy requires discussion in Slack if expected compute exceeds ~$100, involves 4+ GPUs, H100-class accelerators, runs >24h, or creates hundreds of GB of persistent data.
- **Secrets:** shared RunPod API key must be delivered via secret environment configuration, never written to files, logs, checkpoints, PRDs, or commits. User authorization is required before launching paid Pods, downloading model snapshots into shared storage, or changing its registry.

No need to serve the models behind vLLM: training and batched inference can run within the same PyTorch process. Reuse lab run metadata helpers if appropriate.

## 9. Proposed code organization and immutable outputs

Keep code isolated from the archived utility experiments. Suggested layout (adapt to repository conventions):

```text
configs/cross_encoder_v1.yaml
experiments/luna_pairwise_cross_encoder/
  data_contract.py
  models.py                 # independent + antisymmetric cross-encoder
  losses.py                 # observed-count binomial loss
  train.py
  freeze.py
  evaluate.py
  report.py
  verify.py
  README.md
  pixi.toml / pixi.lock     # if a self-contained subproject is appropriate
  tests/
results/luna_pairwise_cross_encoder_v1/<immutable_run_id>/
  audit/input_manifest.json
  audit/split_ledger.csv
  audit/PRE_FLIGHT.md
  analysis_plan.lock.json
  configs/
  selection/fold_metrics.csv
  selection/source_only_selection.json
  final/checkpoints/         # or manifest links to durable artifact storage
  final/metadata.json
  final/predictions_sealed.parquet
  evaluation/metrics.csv
  evaluation/paired_contrasts.csv
  evaluation/family_bootstrap.parquet
  evaluation/figures/
  RESEARCHER_HANDOFF.md
  REPRODUCE.md
  SHA256SUMS
```

**Do not overwrite historical `artifacts/`, `handoffs/`, or frozen result directories.** Use immutable run-specific paths. Git-ignore large checkpoints/accelerator caches and push them to an approved durable artifact store with hash-linked manifests.

## 10. Required figures and handoff

1. **Figure 1: Generalization across populations.** Match the two architectures on known-outcome reserved, source category-held-out and novel factorial outcomes. Identify source CV selection numbers separately from reserved label evaluations.
2. **Figure 2: Primary factorial comparison.** Show mean log loss of cross-encoder vs independent scorer, with paired family-bootstrap difference and chance reference; include R0/R1/R2 only when comparison populations are verified identical.
3. **Figure 3: Error structure.** Tradeoff/single-axis/concordant by construction, plus confidence/calibration. Descriptive subgroup analysis only.

`RESEARCHER_HANDOFF.md` must include:

- A plain-English *teach-back*: exact algorithm, same-backbone control, which weights trained, mathematical choice objective, source observations used, and how position/order was handled.
- Hyperparameters actually searched/chosen, category folds, seed variability and selected checkpoints.
- Which results are retrospective source generalization, already-exposed factorial exploration, and genuinely independent reserved-response evaluation.
- Exact primary log-loss difference with uncertainty, absolute losses, family/domain counts, and matched-baseline results.
- Diagnostics: training vs held-out behavior, truncation, overconfidence, symmetry, calibration, and sample overlap.
- Code commit, dataset/model/tokenizer revisions and hashes, optimizer and GPU details, paid GPU cost, artifact locations, and reproducible commands.
- Discrepancies between planned and realized methods, unresolved uncertainties and failed tests (do not hide exceptions).
- An explicit final recommendation: is joint scoring worth pursuing on a **new prospective bank**, or is the evidence unpersuasive? **No automatic next experiment under this PRD.**

## 11. Acceptance criteria and definition of done

This study is complete only when:

- [ ] All original and factorial input data are located and their identities, counts and hashes verified (or blocking issues are documented and execution stops).
- [ ] Both predictors share an identical pretrained ModernBERT-base initialization with pinned checkpoint/tokenizer and matched training data.
- [ ] Cross-encoder genuinely jointly attends across the text pair; independent scorer encodes each outcome separately.
- [ ] Exact antisymmetry, observed-count likelihood, source-only folds, position treatment and no-leakage rules pass automated tests.
- [ ] Source-only model selection and the three-seed final fits are completed with frozen configs/checkpoints.
- [ ] Complete sealed probabilities are produced for every allowed held-out and factorial comparison before test labels are loaded.
- [ ] The primary 100-tradeoff paired log-loss contrast and family-clustered interval are computed and reported regardless of sign or statistical significance.
- [ ] All secondary metrics, seed variation, source-generalization results, figures, and exact baseline comparability are audited.
- [ ] Artifacts and manifests are durably stored outside disposable Pods, cost recorded, and experiment-specific Pods deleted.
- [ ] A self-contained researcher handoff and a one-command verification/reproduction guide are delivered.

**Scientific stopping rule:** When the above are done, **stop**. Do not tune to factorial failures. Use a separate discussion/PRD if a later fresh-bank confirmation is warranted.

## 12. Reference sources

- ModernBERT model card: https://huggingface.co/answerdotai/ModernBERT-base
- ModernBERT architecture / training overview: https://huggingface.co/blog/modernbert
- Hugging Face CrossEncoder training documentation (implementation reference, not a replacement for custom antisymmetric/binomial behavior): https://sbert.net/docs/cross_encoder/training_overview.html
- Original project: https://github.com/mohanwugupta/abstract-task-feature-space
- Lab RunPod infrastructure: https://github.com/mohanwugupta/SPAR-Super-Lab-Infra
