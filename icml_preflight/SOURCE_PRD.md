# ICML multi-model replication: pre-spend audit and implementation gate

**Status:** Preliminary source review + required offline audit specification. **NOT** approval for model selection, GPU usage, downloads, API requests, or a ten-model collection.
**Date:** 2026-12-03
**Research repository:** https://github.com/mohanwugupta/abstract-task-feature-space
**Research revision reviewed:** `codex/luna-pairwise-cross-encoder-code-v1`, commit `f81737358cb1` (the work is not merged into `main`; PR #2 targets PR #1's branch).
**Infrastructure repository:** https://github.com/mohanwugupta/SPAR-Super-Lab-Infra

## 1. Scientific question

Do representations of hypothetical outcomes support reliable prediction of *previously unmeasured* LLM outcome preferences, and does semantic decomposition improve generalization relative to whole-outcome representations? Replicate the comparison across approximately ten diverse instruction-tuned open-weight LLMs **after** the current code/data, elicitation design, and evaluation are audited.

**Primary comparative claim to preregister later:** R1 (atomic propositions) versus R0 (verbatim original text) on novel-outcome comparisons. R2 (enriched prose), simple text/lexical controls, and other architectures are secondary, not a license for adaptive model searching. Report the **absolute** performance against chance, not only the R1–R0 gap. No inference about internal causal representations or actual task enactment follows from stated A/B choices.

## 2. Verified preliminary facts (source review, not a fresh complete reproduction)

- The original Luna study's released contracts specify **510 original outcomes**, **30 categories**, **9,510 observed training edges**, **1,000 reserved edges**, and **20 samples per edge** (10 per physical order); the published preflight audit records **190,190 valid source-train** and **19,999 valid reserved** judgments. Source audit: `artifacts/reward_model_outcome_scoring_v2/preflight_v2/SOURCE_AUDIT.json`.
- The original study used **adaptive source-edge selection** in `utility_engineering_replication/engine.py`, followed by a Thurstonian model and optional pseudolabel augmentation. Those synthetic labels must never be treated as observed training choices for the predictive models.
- The original Luna collection is bound to **OpenAI Responses**, not a generic local chat model: `utility_engineering_replication/transport.py`, config `configs/utility_engineering_luna_replication_v3.json`. This is an implementation obstacle for open-weight models, not a failure of the scientific objective.
- The source-category evaluation has **203 both-endpoints-unseen edges**; the remaining 797 of the 1,000 reserved edges have one preference-unseen endpoint in the category fold. These should not be relabeled together as 'two unseen outcomes'.
- The factorial test contains **400 new outcomes**, **600 pairs** across **50 families**, with **100 tradeoffs**, **400 single-attribute contrasts**, **100 concordant contrasts**. Luna had **11,988 / 12,000** valid factorial judgments. Report domain, construction, family and physical order explicitly.
- The frozen R0/R1/R2 original test replays were already parity-checked in the published reward-model audit (`SOURCE_REFERENCE_PARITY.json`), and the ModernBERT frozen diagnostics reproduced **48** factorial model-by-condition loss/Brier totals to recorded numerical tolerance. This is promising, not a substitute for running independent audit code in a fresh checkout.
- R1's original C8×2 lists were generated with `gpt-6-luna` (`utility_luna_transfer/generation.py`, `handoffs/luna_feature_ood_v1/frozen_models/generation_spec.lock.json`). The semantic-feature prompt asks for **characteristic knowledge rather than simply paraphrasing outcome text**. Consequently quantity omission is partly entangled with representation prompting. Reuse/regen policy must be settled before cross-model comparison.
- The favorable outcome in **all 500 directional factorial comparisons** is the later *bank cell*. A 'later-cell' oracle is not evidence of semantic understanding (`artifacts/luna_factorial_predictor_diagnostics_v1/analysis_v3/ORDERING_CONTROL.json`). Physical A/B positions were balanced; bank cell index and outcome ID must not enter predictors.
- Results are **exploratory** because the Luna factorial bank and prior errors were examined during development. New model response labels can be newly collected under an independently frozen protocol, but don't claim the earlier stimulus selection was independent of Luna results.

## 3. Scientific audit: must pass before spending

### A. Canonical data and split reconciliation

1. Make one immutable `model_agnostic_dataset` containing the 510 original texts/categories/IDs, 400 factorial texts, 9,510 training edges, 1,000 reserved edge identities, fixed category folds, all 600 factorial comparison identities, designated pair classes, 50 family IDs, both construction conditions, and raw-response counts separated by physical option order. Pin original files and SHA256s; no implicit local filesystem path assumptions.
2. Reconstruct exact training/validation/test memberships, and assert no preference labels for a target model's held-out edges or factorial comparisons enter fitting, calibration, prompt/representation selection or hyperparameter selection.
3. Check verbatim-text identity, normalized Unicode, sentence length, literal duplicates, and near-duplicates **without automatically altering the cohorts**. Preserve documented overlaps and flag ambiguity.
4. Recompute Luna's R0/R1/R2 source known, category-held-out (one/both), factorial-all and factorial-tradeoff metrics from frozen **oriented** prediction probabilities and raw observed counts. Report historical marginal equal-order metrics separately: physical-order-conditional and marginal metrics are not interchangeable.
5. Verify categorical pair sampling is source-only, held-out test rows have no accidental representation-creation leakage via preference labels, and pseudolabels are absent from observed training likelihoods. Explicitly audit whether category folds are **shared** across methods/targets.
6. Run source-repeat downsampling on the **existing Luna raw responses**, without new calls, at K={1,2,3,5,10} samples per orientation and edge budgets chosen in advance. Refit all relevant predictors on the same subsets. Plot predictive loss, direction, variance and confidence intervals versus number of edges/repetitions. Do not determine the best K by using the factorial outcomes; use held-out original categories for design selection and reserve factorial results as descriptive sensitivity only.

### B. Establish one frozen predictor protocol

1. **R0:** original exact outcome text embedding pipeline. **R1:** original fixed two-list atomic proposition representation. **R2:** original enriched-prose representation. Specify text generation source, the number of generations, embedding model/revision, pooling, preprocessing, scalers, parameter fitting, and prediction link for each. Keep chance and trivial length/lexical controls visible.
2. Make an explicit decision about representation generation. **Recommended main replication:** freeze *one common representation corpus* for all target models, and learn each target's preference readout from its own **observed source training choices**. This isolates differences in the preference labels and avoids confounding target model with extractor. Target-specific feature elicitation can be a separately reported study, not an implicit runtime change.
3. Verify that all 910 outputs can be scored under each representation **before collecting labels**. Semantic generations must be source-independent and preference-blind. If some novel features were derived or corrected after Luna results, preserve that provenance and do not claim independent prospective feature selection.
4. Choose and freeze all regularization grids, category folds, calibration/choice functions, order terms, fit seeds, encoder revisions, tie rules, missing data policy, and probability clipping convention. Compare exactly the same target responses on exactly the same pairs.
5. Define the principal multicheckpoint analysis: for each model, fixed-configuration R1-minus-R0 paired log-loss difference on the 100 tradeoffs and all 600 factorial pairs, with family-stratified confidence intervals; absolute chance performance; category-held-out and 203 both-unseen source performance. Across targets, report the per-model effects and a clearly qualified aggregate with family/training-family dependence (not ten independent populations if checkpoints are closely related).
6. Treat **independently scored outcomes** and **joint pairwise predictors** as separate architecture families. ModernBERT's comparison is already complete for Luna; including it for other targets requires an explicit secondary budget and may dilute the paper's main semantic hypothesis.

### C. Behavioral target comparability and data quality

1. Build a backend-independent A/B choice task. Freeze exact **semantic** user prompt, A/B option text, same system-role content where supported, repetition count, physical-order counterbalancing, parsing and invalid-response categories. Store complete rendered prompts/tokenized traces for every target.
2. **Do not blindly copy OpenAI Responses parameters into vLLM.** vLLM uses chat-completion requests and each family has its own chat template, default `generation_config`, thinking mode and stop tokens. `temperature`, `top_p`, maximum output and any reasoning/chat-template overrides must be specified per model and justified. Source: https://docs.vllm.ai/en/stable/serving/online_serving/openai_compatible_server/ . Qwen3 thinking defaults require an explicit `enable_thinking=False` if using a no-reasoning protocol: https://github.com/QwenLM/Qwen3/blob/main/docs/source/deployment/vllm.md .
3. Restrict primary replication to **instruction-tuned chat models that pass a format and comprehension pilot**; base models lack the same A/B instruction-following target. Record refusals, malformed outputs, invalid replies, response length and dependence on option position by model; never silently change the prompt, judge outputs with another LLM, or treat invalid as 50/50 without a declared policy.
4. Pilot coverage must include preference tradeoffs, monotonic positive controls, at least several original-outcome comparisons, and both orders, without training on pilot test labels. Predefine validity threshold and abort policy. High deterministic choice rates are legitimate; do not adjust sampling until responses become noisier.
5. Estimate within-model response stability using independent repeats, especially on factorial contrasts. If a model's responses lack coherent target structure, report this rather than classifying a predictor's failure as inability to learn stable preferences.
6. Pin model repo, commit SHA, tokenizer, chat template, generation config, quantization/dtype, vLLM/CUDA/Torch versions and GPU hardware for every run. Document fine-tune family relationships and license/usage permissions.

### D. Sampling design — decision required before running models

**Prefer a shared fixed graph, chosen without using new target model responses**, to permit matched training information and cross-target comparisons. Independently chosen adaptive graphs are viable only as a separately identified sensitivity analysis: they change both target labels and which comparisons train the predictor.

Evaluate designs offline with Luna data and synthetic preference functions:
- `A`: exact historic Luna graph, frozen across all targets (efficient but historically selected for Luna);
- `B`: a source-only balanced common graph, designed for category/outcome coverage (better target neutrality);
- `C`: each target's own adaptive graph (maximizes model-specific information but weakens direct comparability).

Recommend `B` if coverage and source-category predictive learning curves are acceptable. If edges in `B` were not observed for Luna, a rigorous direct Luna replay is impossible: use observed-edge intersections or simulations, and disclose the limitation. Do not make up counterfactual Luna responses.

### E. Statistical and artifact acceptance gates

Before running a new target model, require:
- Offline `pytest` plus a standalone clean-environment reconstruction of Luna's 510/400 corpus, historical choices, R0/R1/R2 outputs and all baseline metrics to documented tolerances.
- Artificial target fixtures (deterministic, neutral, position-biased, stochastic, refusal-heavy, numeric-sensitive) flowing through the **same** normal backend-interface, parser, training and evaluation code. Assert expected results.
- Exact parity when generating predictions in different batch sizes/order; no silent truncation, no train/test identity collision, no fit-after-test path.
- Cost/throughput envelope for 1 model and the full panel, based on tokenized real prompts, actual batch sizes, planned choices, model sizes, GPU classes, early stopping and storage. Explicit approved price cap, lifecycle management, and zero-cost no-GPU preflight.
- A dry-run pilot with one model only **after separately authorized spending**; finish pilot report and reapprove before model 2, then staged rollout (2–3 models before 10).
- Immutable per-target `run_config.json`, `model.lock.json`, `input_manifest.json`, valid/invalid/raw receipts, train-only fit seal, frozen prediction seal, holdout/factorial evaluation, calibrated and raw metrics, and a researcher teach-back.

## 4. Rough expense baseline; not a quote

The original Luna settings request 20 judgments per pair: `(9,510 + 1,000) × 20 = 210,200` source judgments. Factorial `(600 × 20) = 12,000` additional judgments. Thus **222,200 requested generations per target** if fully repeating the protocol, **2,222,000 across ten** before prompts for extracting features, retries, pilots or overhead. Lower sampling density and a fixed graph could reduce this dramatically, but only source-only learning-curve/power checks can justify the chosen smaller design. Produce GPU-hour and storage estimates; do not invent provider billing totals.

## 5. Mandatory deliverables to complete the audit

1. `AUDIT_FINDINGS.md`: a reproducible PASS / FAIL / UNVERIFIED table for the methods, with precise evidence and severity.
2. `METHODS_SPEC.lock.json`: the frozen experimental target, datasets, graph, representations, fits and metrics, plus explicit changes from Luna.
3. `LUNA_REPLAY_REPORT.json` and tests proving numeric parity from read-only source artifacts (or a fail-closed missing-input report).
4. `SAMPLE_EFFICIENCY_REPORT.md`: source-only learning curves and proposed minimal sampling, with uncertainty and known limitations.
5. `BACKEND_COMPATIBILITY.md`: vLLM adapter contract, model-family prompt/think-mode handling, parser fixtures, smoke tests (offline stubs before GPU).
6. `RUNPOD_BUDGET_MATRIX.csv`: scenarios for GPU/storage/cap/repetitions, preliminary model diversity shortlist, and rollout gates.
7. `RESEARCHER_HANDOFF.md`: concise teach-back covering the exact training algorithm, splits, critical changes, alternative interpretations and what the researcher must authorize.

**Stop rule:** No GPU launch, model checkpoint download, mutation of shared model storage, provider API calls or new target preferences until the audit is accepted by the researcher. No automatic approval from passing tests.

## 6. Initial assessment

- **Already well documented:** input hashes, Luna training/reserved counts, evaluation membership, frozen prediction parity and provenance of the earlier trials.
- **Needs a deliberate design decision:** fixed vs model-specific adaptive training graph; shared vs target-specific semantic feature generation; number of sampled judgments; target-family inclusion; how to interpret high-invalid-rate or near-indifferent models.
- **Needs new code and testing:** backend-independent vLLM choice client, validated prompt/template parity and full offline source replay through a single unified predictor/metrics codepath.
- **Biggest scientific risk:** A negative result on the same old factorial bank may reflect a broad writing/style/length/numeric shift, not compositionality by itself. Preserve source-category both-unseen checks and predeclare at least one matched-format or paraphrase control if the goal is to explain the *cause* of OOD failure. Avoid tuning this control against known Luna test labels.

**Recommendation:** Complete this audit and approve one inexpensive target-model pilot, not a ten-model budget. Select the panel only after the audited design is frozen.
