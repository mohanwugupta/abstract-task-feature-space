# ModernBERT pairwise comparison — preflight researcher handoff

December 2, 2026, America/New_York. **Implemented and tested offline; real pretrained training, model selection, final evaluation and empirical figures have not run.** No new paid resources were launched and no pretrained weights were downloaded. This is separate from the completed Skywork study.

## What is ready

The independent control applies a shared Transformer and scalar head to each exact outcome separately, then subtracts values. Its inference caches one scalar per unique outcome and reuses that value in every comparison. The experimental model tokenizes both descriptions together through the native pair API, permitting joint attention, and computes half the difference of the joint forward and reverse scores. Both use first-CLS pooling, all encoder weights trainable, identical pretrained initialization and paired-seed head initialization, no head bias, and one learned display-order scalar.

The loss sums the actual observed canonical-A and canonical-B judgments in each physical-order cell. Uniform edge minibatches estimate the global valid-judgment-normalized binomial objective; two order cells remain grouped. Effective batch is 16 edges, default microbatch four; only the microbatch may change for memory. AdamW uses the two prespecified learning rates, matrix weight decay 0.01, zero decay for gamma/norm/bias, 10% warmup and linear decay, and gradient clipping 1.0. BF16 autocast is conditional on GPU support, while parameters and count-loss numerics remain FP32. Eager attention and disabled compilation/TF32 are explicit engineering choices.

Exactly five original category folds × two rates × two architectures produce 20 selection fits, evaluating epochs 1–3. Each fold excludes every training edge touching its held-out categories. Pooled judgment-weighted excluded-training-edge loss chooses rate and epoch; an edge spanning two folds may appear twice in source-selection validation. This is model selection, not independent evidence. The original 1,000 reserved labels never choose schedules. Five selected checkpoints per architecture yield one category-held-out prediction per reserved pair under its frozen owner mapping. Six final fits use seeds 20261202, 20261203 and 20261204. Separate three-seed **probability averages**, not logit averages, form architecture summaries. An averaged probability model need not have the exact scalar/transitivity structure of each individual independent fit.

## Verified inputs

The audit reparsed raw `original_responses` and `flipped_responses`, verified canonical choices against the frozen exports, and independently reconstructed factorial counts from response rows. This establishes actual crossed choice/order counts; gamma is not inferred from display totals.

| Population | Verified |
| --- | ---: |
| Source outcomes / categories | 510 / 30 |
| Observed training edges / valid judgments | 9,510 / 190,190 |
| Reserved edges / valid judgments | 1,000 / 19,999 |
| Invalid source responses, retained as excluded | 11 |
| Reserved both-unseen comparisons | 203 |
| Factorial outcomes / families / domains | 400 / 50 / 10 |
| Factorial pairs: single-axis / concordant / tradeoff | 400 / 100 / 100 |
| Factorial valid / unresolved scheduled responses | 11,988 / 12 |
| Tradeoff valid judgments | 1,998 |
| Tradeoff resolved majorities / ties | 93 / 7 |

All 910 descriptions are unique, byte-exact and hash-joined. The label-blind native-tokenizer audit covered all planned source/reserved/factorial pairs in both orders: longest single 112 tokens, longest pair 223; frozen cap 256, zero truncation. Exact manifests, original source paths/hashes, fold ledger and sequence audit are under `audit/`. The previously collected datasets, models, taxonomies and predictions are unchanged.

## Evaluation and reporting implementation

All 14,800 planned forecast rows (individual seeds, probability means and selected-fold forecasts) must be complete and sealed before the new evaluation process reads its answer files. The optimizer/selection file allowlist rejects target imports, original target/baseline sources and nontraining prepared files. It is an accidental-leakage guard, not a malicious-code sandbox. Historical labels and results were already exposed and are read during provenance auditing; there is no claim of whole-project blindness.

Primary contrast: judgment-weighted, physical-order-conditioned tradeoff log loss, cross minus independent. Original domain-stratified family bootstrap draws preserve all 50 families, both constructions and 10 domains; each resample recomputes total NLL divided by total valid judgments. Seed SD/range are separate from fixed-fit family uncertainty. Secondary outputs include known-identity and category/both-unseen reserved tests, all 600 pairs, contrast/construction/domain summaries, Brier, tie-aware majority accuracy, confidence, entropy and calibration. Three figure generators and the complete final handoff/recommendation pipeline have been exercised on synthetic fixtures, not reported as empirical findings.

Archived R0/R1/R2 are harmonized from their oriented probabilities on the exact same valid response rows. This PRD changes the estimand from the earlier equal-order marginal metric: original R1 marginal loss **0.9191665501 remains preserved separately**, and must not be substituted as the new conditional, judgment-weighted reference. No original model is retrained.

## Environment, provenance and tests

Pinned `answerdotai/ModernBERT-base` model/tokenizer: `8949b909ec900327062f0ebf497f51aef5e6f0c8`; public Apache-2.0; upstream weight SHA256 `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`. Only metadata/tokenizer fetched. No model weights or shared pool changes.

Infrastructure main reverified at `4cde20faec336b8613aa6de2177a6272f7619f25`; actual docs and registry preserved in the package. ModernBERT is absent from that registry. Mounted availability remains unknown; registry presence would not establish installation. Separate Pixi environment/lock pins Python 3.11.8, Torch 2.8.0 and Transformers 4.56.1, installed without altering historical environments. Code/config/test hashes are bound to `audit/TEST_STATUS.json` and `PREFLIGHT_SEAL.json`; runtime metadata records the actual commit, GPU driver, dtype and seeds during execution.

Tests include tiny **real ModernBERT** forward/backward, native pair IDs, antisymmetry and position complementarity, matching encoder/head initialization, checkpoint reload, scalar-value reuse, binomial optimum and unrolled likelihood, grouped microbatch weighting, synthetic held-out preference recovery, category filtration, forbidden imports, immutable hashes/cache recovery, probability rather than logit averaging, weighted paired bootstrap, synthetic evaluation/three figures, backup readback, and fake-API owned-Pod shutdown. RED, intermediate failed attempts and final GREEN logs are retained. The first float32 LBFGS fixture needed an appropriate numeric optimum tolerance and a separate analytic-gradient check; a test import-path error was corrected. No production gate was relaxed to improve utility results.

## Spending and remaining gates

**New paid expenditure: $0.** No GPU throughput, training time, actual chosen hyperparameters, empirical primary effect or architecture recommendation exists yet. The code does not infer any of those from CPU synthetic fixtures.

Next request: authorize at most **$3 total** for a single real smoke Pod (up to two hours at a maximum $1/GPU-hour, plus $1 noncompute reserve), and authorize adding the pinned approximately 0.6 GB ModernBERT checkpoint if absent. The lab maintainer must approve the registry/cache addition; prior Skywork approvals do not cover this model. Choose the cheapest fitting available GPU, with 24 GB only an initial candidate. The smoke uses 20 source pairs, checks both architectures, gradients, memory, determinism, swaps and reloads, and projects the full workload.

After smoke, return measured VRAM/throughput and seek a separate full-run budget before 20 selection plus six final fits. The maximal retained epoch-checkpoint count is 78 (60 CV plus up to 18 final), approximately 47 GB; optimizer/RNG scratch adds local space. An approved independent backup destination is required alongside the Global Volume. Unique learned checkpoints must not exist only on disposable Pod disk or shared hot cache. The code includes export manifests and independent controller-copy verification, with no unapproved upload. Cost reconciliation and final account shutdown will require real operator receipts.

Per PRD §7 Gate 2 and §8, paid RunPod resources and checkpoint additions require explicit authorization. The requested full scientific conclusions remain pending that gate. Stop after the bounded study and handoff regardless of the result; do not tune against factorial failures or begin a new prospective bank automatically.

See [REPRODUCE.md](REPRODUCE.md), [PRE_FLIGHT.md](audit/PRE_FLIGHT.md), and the package [RUNPOD_GUIDE.md](../../../luna_pairwise_cross_encoder/RUNPOD_GUIDE.md).

## Preflight revision before execution

The final check against actual baseline files found that the new adapter expected a literal `category` panel, whereas the archive uses `category0` through `category4`. The initial synthetic fixture had masked that schema difference. Preflight v1, its code snapshot and all test evidence are preserved with `PRELAUNCH_JOIN_FAILURE.json`. Preflight v2 reuses every sealed input and analysis-plan byte unchanged, fixes the owner-fold lookup, adds the real-schema regression fixture, and requires an explicit baseline contract audit before GPU authorization. No real training, predictions, model selection or utility results existed at correction time; no search or estimand changed.
