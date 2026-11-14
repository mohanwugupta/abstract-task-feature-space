# PRD — Semantic Feature Elicitation, Representation, and Appendix-Ready Validation

**Project:** SPAR Fall 2026 — Abstract Task Feature Space  
**Repository:** `mohanwugupta/abstract-task-feature-space`  
**Status:** Authorized implementation plan; **not** a report of completed experiments  
**New paid API authorization:** **Up to $150 USD TOTAL**, inclusive of all stages, retries, judgments, and any new API-related expenses. Do not spend the full amount merely because it is authorized.  
**Primary application:** Preferences among real tasks performed by an AI assistant. Utility Engineering is a measurement-validation testbed, not the final research question.

## 1. Scientific objective and argument

Develop an auditable method for eliciting semantic properties of outcomes or tasks and testing whether those properties help predict a model's preferences. The finished validation should support a coherent appendix with four linked claims:

1. **Measurement:** Elicitation produces meaningful, reasonably reproducible properties, and we know whether increasing the feature budget improves coverage rather than adding noise.
2. **Prediction:** Semantic-feature representations add out-of-sample information beyond the original description and beyond generic text elaboration. Any modeling improvement is evaluated on genuinely new outcomes.
3. **Scope:** The representation preserves several important consequence-related relationships but has known limitations for arbitrary actor/role binding and direct behavioral preference reconstruction. Those limitations define the initial task-preference study.
4. **Transfer decision:** We can explain what is ready for a same-actor task-preference pilot, what remains exploratory, and what claims are not justified.

**Do not optimize headline R² at the expense of measurement validity.** The central question is whether a reusable, interpretable measurement pipeline can support subsequent task-choice research.

## 2. Established evidence — preserve, reconcile, do not overwrite

Read the actual repository files and manifests before coding. The names below refer to existing reports; locate their canonical paths and underlying receipts rather than relying on this PRD's abbreviated descriptions.

- `UTILITY_FEATURE_SCREENING.md`: eight-candidate prompt screen, with **C** frozen as primary and **E** as complementary. The current Utility Engineering feature generation uses C; the tested C output has an eight-feature maximum per call. Prior reviews were AI-assisted, not independent human ratings.
- `DISTRIBUTION_EXTENSION_REPORT.md`: fixed **60 outcomes**, **30 source categories**, two valid C generations each, **944 native propositions**. Sampling was stratified using the released GPT-4o utility ranks; it is *not* an IID population sample. The earlier 23-family coding was incomplete and did not predict utility well. Preserve the historical negative result, including the correction that its purported `row_permutation_mae_reference = 0.53` was a permutation *tail probability*, not a shuffled MAE.
- `EMBEDDING_PCA_VALIDATION_REPORT.md`: frozen MPNet feature-level PCA → outcome averaging → nested Ridge: **MAE 0.5726, R² 0.4636, Spearman 0.6386** in 30 whole-category out-of-fold tests. MPNet original-outcome embedding: **MAE 0.7551, R² 0.0978**. Mean feature embeddings: **MAE 0.6312, R² 0.2989**. The incremental PCA-versus-feature-mean MAE difference is uncertain. MiniLM is a robustness comparison, not the primary model.
- `SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md`: controlled evidence that consequence direction, enablement, beneficiary and success information are accessible under the diagnostic reader; small samples, some lexical controls, and no general proof of semantic reasoning. Frozen utility-score edits moved in expected directions in five warranted cases; these were synthetic changes, **not** new observed GPT-4o preferences.
- `ACTOR_ROLE_VALIDATION_REPORT.md`: actor identity can be partially decoded but fails to generalize reliably across wording templates. In the unpaired MPNet probe, topic-held-out balanced accuracy was **75% full versus 54.3% PCA**, with **46.3% versus 45.4%** under joint topic/template holdout. Do **not** claim generic actor-role competence. This limitation is acceptable only for an initial task study in which the acting assistant is fixed or actor metadata is explicit.
- Existing observed-choice results remain weaker than released utility prediction: MPNet PCA matched **67/119** resolved graph edges and **7/12** jointly excluded released-holdout edges, reconstructing **2/28** resolved complete triads. A scalar ranking's transitivity is mathematical, not evidence of recovered behavior.

The released GPT-4o utilities are **estimated from a shared pairwise-preference graph**. Even new held-out outcome IDs do not make those public utility targets independent measurements of preferences. Do not report predictions of them as evidence of the model's internal causal mechanism.

### Phase 0 deliverable: evidence and claim ledger

Before any new API calls, export a traceable `evidence_ledger.csv` with claim, empirical numerator/denominator, unit of analysis, sample-selection method, validation split, confidence interval or p-value definition, data path, code path/hash, status (`established`, `exploratory`, `unsupported`), and appendix location. Reconcile all counts, definitions, baselines, source holdout vs OOF comparisons, and duplicated reports. Preserve every previous report/artifact byte-for-byte. Maintain a `CHANGELOG_AND_CAVEATS.md` including selection history and prior hypothesis-generating analyses. This is a *consolidation*, not retrospective preregistration.

## 3. Data partitioning: protect a one-time validation cohort now

Define three disjoint purposes:

- **Existing development cohort (D60):** the 60 released-utility-stratified outcomes and existing C 8×2 generations. This cohort has already influenced decisions and can support diagnosis, semantic screening and exploratory model comparison, but **not** new confirmatory claims.
- **Prompt-screening subset (S24):** select **24 of D60** without consulting utilities during selection, covering source topics/categories as widely as possible. This is nested in D60 and is *not* a new independent validation set. Fix IDs and a seed before new calls.
- **Final validation cohort (V120):** sample **120 previously unused outcomes** from the remaining approximately 450, aiming for four per each of the 30 source categories. Use a deterministic preregistered seed and *only* source IDs, category metadata, description texts and dependency/template groups. Do **not** use utility values, rank bins, observed preference directions, or any result from the new modeling comparisons to select examples. Exclude prior development/prompt examples and near-duplicate/dependent templates crossing D60↔V120 where feasible. If four/category cannot be obtained under dependency exclusion, document the shortfall, apply a prespecified category-balanced fallback, or stop; never quietly substitute utility-stratified sampling.

Freeze the **V120 IDs and inclusion rules at Phase 0**. Keep their target values inaccessible until all elicitation prompts, encoding rules, aggregation methods, model-selection algorithm, and analyses have been sealed. It is acceptable to inspect descriptions in order to generate features. Source target-file bytes can be hashed without parsing their values. Maintain an auditable target-access log. **V120 is new-outcome validation within previously represented source categories, not an unseen-category test**; the released utility graph is also jointly estimated.

Do not spend on V120 before the development-phase gate is passed.

## 4. Phase 1 — Audit current feature measurement (offline)

Use the 944 native D60 propositions, original outcome descriptions and the two independently generated C feature lists. Preserve verbatim text, order, provenance, generation indices, semantic modality and all source hashes.

### Required measures

1. **Repeatability across two generations:** compare outcome-level mean embeddings across runs; report cosine and correlation/ICC-style reliability only when mathematically appropriate for the repeated structure. Analyze semantic-property overlap as distinct from exact string overlap. Avoid declaring an unmentioned feature *false*.
2. **Semantic yield and coverage:** estimate genuinely nonredundant grounded/characteristic properties per outcome, coverage of broad property *types* (causal, affective, experiential, social, material, procedural, etc.), and fraction of speculative or contradictory propositions.
3. **Noise and dilution:** relate within-outcome representational disagreement and feature count to descriptive prediction error, labeling such analyses exploratory, never causal. Identify cases where salient central properties are outweighed by ancillary ones.
4. **Aggregation math audit:** verify that current mean pooling gives each native sentence equal weight, repeated sentences receive more weight, and length varies by outcome. Define how repeated propositions, duplicate exporter records and missing generations are handled.
5. **Interpretability audit:** retain the complete sentence-to-outcome and sentence-to-PC attribution paths; the prior broad-family taxonomy must not silently reenter the primary representation.

Use outcome/category-level uncertainty, not 944 independent-sentence bootstraps. Produce a short `FEATURE_MEASUREMENT_AUDIT.md` and machine-readable per-outcome measures.

## 5. Phase 2 — Elicitation-depth experiment (new paid generation, semantic-only selection)

Keep the **exact frozen C prompt, model configuration and generation contract** for the current baseline. Specify and hash all new variants, the generation model ID, temperature/seed handling if supported, output schema, output token limits, and no-target-access rule. The prior primary model is `gpt-6-luna` with low reasoning; use the supported live configuration actually present, verify current pricing and availability, and do not silently substitute.

On **S24**, compare the following approaches. The table is a **requested maximum**, not a requirement to fabricate features once genuine properties are exhausted.

| Arm | Protocol | Maximum requested per outcome | Role |
|---|---|---:|---|
| C8×2 | Existing frozen C, 8 features × 2 independent calls | 16 | Historical baseline; reuse exact native receipts |
| C8×4 | Same C prompt, 8 features × 4 independent calls | 32 | Independent-sampling depth; add only the missing two calls |
| C16×2 | C-derived long-list prompt, up to 16 features × 2 independent calls | 32 | Longer single-response lists |
| C8+8×2 | Two independent runs, each 8 initial features followed by an 8-feature *novelty-focused* continuation using only the initial list and original description | 32 | Iterative expansion and explicit gap-finding |

Keep separate provenance for an iteration's first and second stage, including the exact prior-list context. A stopped list or short response is valid if no further defensible features are available. Do not concatenate the previous two C8 lists into a fake single 16-item response. Preserve duplicates within genuine independent generations for reliability calculations, and distinguish them from accidental duplicate exports.

**Optional prespecified descriptive comparator:** C+E, using the previously screened E prompt to test complementary affective/experiential coverage; do not add it to the primary prompt competition after looking at utility performance. If implemented, authorize and preflight it within the same total budget.

### Outcome measures — evaluated without utility labels

- **Grounded nonredundant yield** per outcome and per dollar (primary semantic measure): number of different entailed/characteristic properties, conservatively matched across paraphrases, with no direction/beneficiary reversals merged.
- **Marginal yield and saturation:** plot cumulative nonredundant grounded properties at comparable sampled feature counts (8, 16, 24, 32 where observed), and distinguish additional coverage from rephrasing.
- **Reliability:** independent-sample semantic overlap and similarity of outcome-level pooled vectors; compare at matched number of calls and matched number of elicited sentences where feasible. Iterative rounds are not independent of their preceding list.
- **Validity:** entailed / characteristic / speculative or unsupported, explicit contradictions and hallucinations; differentiate generative suggestion from actual applicability.
- **Property types:** causal direction, negative/positive consequences, actor/beneficiary, success/failure, procedural burden, affect, resources and other types. Do not require every outcome to have every type.
- **Efficiency:** realized number of propositions, calls, input/output/reasoning tokens, latency and actual settled USD cost, not merely nominal 32-feature caps.

### Semantic review

Create a frozen judgment rubric with feature IDs, source outcome, evidence spans and decision reasons. Use at least one *separate* evaluator/configuration where available; mask arm identity and exclude utilities/preference labels. A second reviewer/adjudicator may check disagreements within budget. Audit a preregistered random sample plus all critical directionality/role conflicts. Automated agreement is not human reliability. If no independent human annotations are obtained, state explicitly that validity coding is AI-assisted and show the exact audit sample and disagreement rate.

Conservative semantic matching must respect negation, causal direction, beneficiary, modality and scope. Never cluster `prevents harm` with `causes harm` merely because cosine similarity is high. Store cluster members and every matching judgment for inspection; report sensitivity to conservative thresholds. The clustering/matching here is **measurement/audit only**, not the old 23-family predictor coding.

### Elicitation selection gate

Freeze a ranking rule before any calls. Prefer the arm with stronger **grounded nonredundant yield and cross-run reproducibility** at reasonable cost, while rejecting meaningful increases in unsupported/contradictory features. Use a lexicographic or explicitly weighted utility-free rule; record ties and select the simpler/cheaper arm if evidence is uncertain. Do **not** choose a prompt by MAE/R². Retain every arm and its negative results in the appendix. If no arm beats C8×2 convincingly on semantic quality or reliability, retain C8×2 as the primary protocol and explain why; do not manufacture a new winner.

A pilot with just 24 previously selected outcomes is development evidence, not definitive population-level proof of saturation.

## 6. Phase 3 — Representation and pooling improvements (development-only)

Reuse pinned `sentence-transformers/all-mpnet-base-v2` and existing normalization as the primary model. MiniLM remains an independent sensitivity comparison. Embed **each proposition separately**. Do not fine-tune embeddings, optimize prompts to utilities, or use hand-coded broad-family labels as predictors.

After the semantic-only elicitation selection, generate any missing selected-arm features for the remaining D60 outcomes and freeze native receipts. Keep historical C8×2 available on all D60 for matched baseline comparisons.

### Predeclared representation ablations

| ID | Feature source | Outcome pooling | PCA basis | Question |
|---|---|---|---|---|
| B0 | C8×2 | Ordinary sentence mean | Individual-feature PCA | Reproduce frozen reference |
| B1 | Selected elicitation arm | Ordinary sentence mean | Individual-feature PCA | Does more/better elicitation help? |
| B2 | Selected arm | Reliability-weighted semantic clusters | Individual-feature PCA | Do reproducible properties help? |
| B3 | Selected arm | Groundedness-weighted sentences | Individual-feature PCA | Does suppressing speculation help? |
| B4 | Selected arm | Ordinary sentence mean | **Outcome-balanced** weighted feature PCA | Is unequal native-sentence count distorting the PCA basis? |
| B5 (exploratory) | Selected arm | Prespecified combination of reliability and groundedness weights | Outcome-balanced PCA | Are the two measurement corrections complementary? |

**Specify weights without utility information.** For reliability pooling, match the same semantic property across *independent runs* with polarity/role-aware adjudication, cap a property's credit at once per run, and give more weight to properties recurring across runs; publish the formula, matched sentences and zero-match fallback. For groundedness pooling, use fixed support weights (illustrative, to be frozen before fitting: entailed = 1, characteristic = 0.5, unsupported/speculative = 0); never silently drop a complete outcome, and preserve the original modality in every output. Include a plain unweighted mean comparator. For outcome-balanced PCA, give each outcome equal total contribution to the training feature covariance (`weight(feature f from outcome i) ∝ 1/n_i`); **still fit on individual feature rows**, not 60 pooled rows.

Choose exactly one **candidate improved pipeline** using a declared model-selection rule on D60 only, after the semantic protocol is frozen. D60 tuning is exploratory and will be reported as such. Strongly prefer the simpler representation within a prespecified uncertainty band; do not allow an unbounded search over PCA dimensions, embedding models, pooling weights or regressors. Candidate K and Ridge alpha can remain the original `{2,5,10,20}` and `{0.1,1,10,100}`; any extension is a separately labeled exploratory sensitivity, not silent optimization.

### Baselines and essential controls

1. Training-mean utility predictor.
2. Original outcome text embedded with MPNet → training-only Ridge.
3. Original C8×2 feature-mean and feature-PCA models.
4. Feature count/length control.
5. **Matched-length textual elaboration control:** on D60 and V120 generate utility-blind prose elaborations of the outcome that are similar in realized token budget to the elicited features but *do not request structured semantic properties*. Freeze the prompt and segmentation/pooling rule using D60 alone. Compare with a length/number-of-sentences matched input pipeline, so a feature advantage is not attributed to extra text or extra language-model computation. Keep original text without elaboration as a distinct control.
6. MiniLM sensitivity for a limited, predeclared set of primary methods; it is not a post hoc architecture contest.

Make comparisons at the **same 60 outcomes and identical whole-category outer folds** with nested training-only hyperparameter selection. Refit PCA/weight construction/scaling within each inner and outer training scope; any learned semantic threshold or supervised feature matcher must be trained without that fold's target information (and without held-out text if evaluating a strict inductive algorithm). Unsupervised feature judgments may be precomputed if independent of utility but distinguish transductive access from inductive deployment. Report MAE, R², Spearman, predicted-vs-actual scatter, category-level error, and paired error intervals. Compare each model to the same-target baselines and audit calibration/residual structure.

**Warning:** Selecting the best method by D60 cross-validation creates a second level of development reuse. Its selected R² is not an independent confirmation. The new V120 evaluation is the only prospective test of the selected candidate.

## 7. Phase 4 — One-time held-out-outcome validation (paid features; freeze first)

Only after: (i) V120 IDs sealed, (ii) semantic elicitation selected without utilities, (iii) one improved pipeline or explicit baseline fallback chosen on D60, (iv) all model hyperparameters/search rules and scoring metrics frozen, (v) budget preflight passes.

For **every V120 outcome**, generate necessary feature lists under the *frozen selected protocol*, the C8×2 comparison protocol, and the matched-length elaboration control. Reuse exact receipts if identical jobs already exist, never synthetic fill-ins. Do not regenerate a favorable subset after seeing predictions. Record failed or partial calls and missingness using a preregistered retry policy.

Train each final prediction model on the corresponding **D60** representation only. Select its K/alpha from D60 using the frozen grouped CV rule; fit its PCA, scaling and Ridge on D60, then transform/score V120 exactly once. No V120 utilities, scores or preferences enter feature selection, prompt selection, pooling weights, PCA, model selection, or QA decisions.

**Primary confirmatory contrast:** paired V120 MAE for the single frozen improved pipeline vs. **C8×2 MPNet feature-PCA baseline** (lower is better). The primary comparison must be declared before utility unsealing. If the fallback is C8×2, report baseline prospective performance and make no artificial improved-versus-self claim.

**Secondary prespecified contrasts:** vs. original outcome text embedding; vs. matched-length elaboration; vs. training mean. Report R², Spearman and Kendall as secondary descriptive metrics; do not compare V120 R² numerically as though it were identical to D60's out-of-fold R². Report multiplicity caveats for secondary analyses and avoid cherry-picking the most favorable metric. Pair uncertainty by **source category/dependency group**, not feature sentence. Report uncertainty for R² and MAE differences where meaningful and avoid overstating small samples.

### Behavioral preference evidence

Where source-observed GPT-4o comparisons exist **between V120 outcomes**, compute observed-only direction agreement using **one common model trained on D60**. Maintain exact orientation, ties, majority information, source release holdout status and observed counts; exclude pseudolabels. Only score fully observed triads, report denominators, and do not call scalar transitivity a validation. The original released utilities were inferred from overlapping preference records: this is a useful but **not independent newly collected choice test**. If observed comparisons are sparse, say so rather than fabricating new ones or treating pseudo-comparisons as observations. Do not use any V120 preference response to alter the model or semantic interpretation.

### Confirmatory interpretation

A favorable result would mean the selected feature-pipeline **predicts unseen outcome utilities on this released dataset**, not that GPT-4o internally represents or causally uses the features. A null result is a scientifically useful result: retain it, describe the development-to-validation drop, and make an explicit task-pilot recommendation based on representation validity rather than re-optimizing V120.

## 8. Phase 5 — Appendix-ready synthesis and figures

Produce **one integrated appendix** with the following thread, supported by exact figures and machine-readable source rows:

1. **Question and study map:** Why Utility Engineering was used to validate a method for later same-actor task-preference research; clear separation of elicitation, vectorization, prediction and behavioral comparison.
2. **Materials and development history:** data/target provenance, D60 utility-stratified selection, prompt C and E screening, failed broad-family coding, reasons for adopting embeddings; transparently distinguish method-development decisions from later tests.
3. **Feature measurement:** reliability of C 8×2, depth/saturation comparisons, groundedness, nonredundant yield, types of properties, and costs. Explain non-elicitation vs false applicability.
4. **Representation:** pinned models, feature-level PCA, outcome pooling, weighting alternatives, PC interpretation limits, and why topical PCA axes are not automatically preference mechanisms.
5. **Utility-prediction validation:** identical development comparisons, one-time V120 test, direct outcome text and elaboration controls, uncertainty, negative findings and actual preregistered selection history.
6. **Construct validity and scope:** concise reuse of existing consequence, enablement, beneficiary, success and actor-voice experiments, including near-chance joint template transfer and limitations of small authored diagnostic samples. Do **not** rerun or reframe these as independently replicated findings.
7. **Behavioral evidence and generalization:** observed comparisons, pseudolabel exclusion, global utility-target dependence, negative triad results, and limits for actual task choices.
8. **Decision and boundary:** what justifies a preliminary pilot with the acting model held constant; where explicit role metadata or a future actor–action–recipient channel is required; what remains to be validated on actual model task choices.

**Primary figures (publication-oriented):**

- Figure A: complete semantic-feature measurement/prediction pipeline and data splits (D60 / S24 / V120), with no target leakage.
- Figure B: feature saturation and semantic-quality tradeoffs by elicitation arm, including cost and uncertainty.
- Figure C: development and prospective V120 predictive comparison, paired improvement and residual/error plot (separately labeled datasets).
- Figure D: representational validity summary showing polarity/direction and actor/voice transfer; do not visually suppress failing conditions.

**Supplementary outputs:** complete prompt wording, generation settings, source receipts, machine-readable annotated features, all model variants including failures, parameter grids, full outcome predictions, PC interpretation explorer, preference graph counts/triads, budget ledger, and test/replay receipts. Include figure captions that specify unit of analysis and evidence type. An appendix table should map each claim to its actual dataset, denominator, confidence range, and caveat.

Generate (i) `APPENDIX_METHOD_VALIDATION.md`, (ii) `APPENDIX_CLAIM_EVIDENCE_TABLE.csv`, (iii) `APPENDIX_FIGURE_CAPTIONS.md`, (iv) `RESEARCHER_DEBRIEF.md`, and (v) publication-quality editable source figures (SVG/PDF plus PNG). Avoid unsupported strong claims about psychological dimensions or GPT-4o internals. Any manual semantic judgments by the coding agent are **AI-assisted** unless independently reviewed by a human.

## 9. Spending authorization and hard controls

**Incremental new authorization:** **$150 total maximum USD**, across generation, semantic judging/adjudication, elaboration controls, retries and all new paid calls for this PRD. This does *not* silently increase the separate $50/$100 caps or change budgets for other concurrent projects. Existing liabilities/reservations in a shared provider account must be reconciled, but this project has its own independent spending ledger. No new model-hosting or paid external services may be committed beyond the same cap.

### Planning envelopes (caps, not spend targets)

| Category | Planning ceiling |
|---|---:|
| Elicitation screening on S24 | $25 |
| Semantic quality judgment, matching and adjudication | $40 |
| Development completion + V120 feature generations | $45 |
| Matched-length elaboration control | $20 |
| Contingency for documented retries / price variance | $20 |
| **TOTAL** | **$150** |

Reallocate unspent envelopes only with a recorded amended preflight; **never exceed $150 overall**. Actual costs may be far below these envelopes.

### Mandatory spend gates

- Before any paid stage, verify current API model pricing, supported parameters, Batch eligibility/discounts if used, and actual provider/token accounting. Never invent prices, “free” calls, or future charges.
- Produce `preflight.json` with unique request IDs, exact dataset/arm/count, token budget (input, generated output, reasoning if billable), prices, anticipated retries, upper-bound USD, existing *settled + committed + reserved* spending and remaining authorization. Include price/version timestamps and hashes.
- Refuse execution if `settled + committed + reserved + stage upper bound > $150`, or if token/cost accounting or current price is unknown. Reserve upper-bound liability *atomically* before dispatching each batch; reconcile settled charges and clear stale reservations only on verified provider evidence. Never dispatch duplicate jobs after timeouts without checking provider status.
- Require explicit `--execute-live` and a hash matching a **fresh** preflight. Dry runs must never access credentials or send requests. Failure/retry logic must obey the same cap. Keep a durable CSV/JSON ledger and export stage-wise cost-per-grounded-feature.
- If the stage cannot fit the cap, reduce sample size or stop **before** spending; do not silently change V120 to a post hoc subset. Prefer stopping to ambiguous accounting.

## 10. Engineering, TDD and reproducibility

Keep a new versioned root, e.g. `artifacts/utility_method_appendix_v2/` with directories `audit/`, `elicitation/`, `semantic_review/`, `representation/`, `validation/`, `appendix/`, `verification/`, `budget/`. Use existing code for source crosswalk, nested category CV, pinned MPNet/MiniLM, PCA, Ridge, graph preferences, source preservation, and API spend tracking. Inspect repository state before writing, and do not overwrite prior analyses.

### Required RED → GREEN tests (write failing tests first)

1. **Source inventory and split:** exact D60 identities, frozen native 944 propositions, S24 ⊂ D60, V120 ∩ D60 = ∅, category quotas/dependency restrictions, target-free sampling, stable hashes.
2. **API protocols and budget:** exact prompt/version request IDs; arm call counts; retrieval/reuse of native receipts; hard cap with pending/reserved liabilities; unknown prices fail closed; retries idempotent; dry run never sends or bills.
3. **Feature quality:** JSON parsing, duplicate detection, stop-short behavior, absent vs false, entailed/characteristic/speculative handling; polarity/role-preserving semantic matching; conservative false-merge tests for `causes harm` vs `prevents harm` and agent/beneficiary reversals.
4. **Pooling:** independent-run repetition counts and within-run deduplication, zero-weight fallback, groundedness judgments never informed by utility, constant-outcome scaling, equal-outcome-weight feature covariance, reconstruction of outcome vectors from stored sentence/cluster contributions.
5. **Prediction leakage:** training-only PCA, pooling rules, scalers, K/alpha and model selection; mutate V120 targets and verify all features/fits/predictions remain identical; block target reads before freeze; enforce independent final scoring once.
6. **Statistics:** known-answer MAE, R², Spearman/Kendall, grouped/paired bootstrap, label-permutation controls, negative R² retention, p-value vs null MAE fields, correct denominator and grouping across category/outcome/sentence levels.
7. **Behavior:** observed-only edge orientation/ties/triads, pseudo exclusion, common fitted score scale for pairwise comparisons, graph uncertainty and source overlap disclosures.
8. **Appendix:** reproducible tables/figure panels from source CSV/JSON (not pasted manually), exact caption Ns and split labels, no unsupported human-review or causal-mechanism claim.
9. **Preservation/replay:** hashes of all original reports, prior model files, existing 60-outcome outputs and other project budget ledgers unchanged; offline numerical replay of selected model and final V120 predictions.

Use `scratchpad_utility_method_appendix_v2.md` throughout, with test-first RED/GREEN evidence, design decisions, failure notes, stage costs and hashes. No silent modifications to previous tests/results. Freeze config and method selection in immutable manifests before utility unsealing. All resulting reports should include exact reproduction commands, dependency/model revisions, provenance and a researcher teach-back of the equations and holdout logic.

## 11. Execution order, gates, and stop conditions

1. **Audit + register V120 before paid calls.** Deliver evidence ledger, sources, IDs, dependency/target-access audit, cost preflight scaffolding.
2. **Measure original 8×2 reliability (offline).** Deliver repeatability/semantic-audit report and frozen quality rubric.
3. **Run S24 elicitation comparison (paid, cap-controlled).** Blind semantic review; pick one protocol by prespecified quality rule or retain C8×2. If validity drops meaningfully or cost accounting cannot be trusted, stop and report.
4. **Run D60 representation ablations (development).** Generate only missing selected-arm inputs; test reliability, groundedness and outcome-balanced PCA; choose one candidate using only D60, retain all ablations and model-search history.
5. **Pre-register V120 analysis, then perform new feature generation (paid).** Run original C, improved protocol and matched-length elaboration for exactly the sealed outcomes as required. If missingness breaks the protocol, report and stop rather than creating a favorable subset.
6. **Run single-shot V120 evaluation.** No retuning or new outcome selection after seeing V120 results. Include real observed-edge evidence only where available.
7. **Write appendix and handoff.** Synthesize positive and negative results into the four-claim scientific story; deliver reproducibility receipts, controls, actual budget, residual limitations and next-step recommendation.

If the improved pipeline fails V120, retain the negative finding and recommend either the frozen baseline or a restricted task pilot. Do not move the validation goalposts.

## 12. Acceptance criteria

Completion requires all of the following:

- **Preserved and auditable:** prior source artifacts and historical analyses unchanged; clear distinction between retrospective development and prospective V120 outcome validation.
- **Measurement examined:** baseline repeatability and marginal valid-feature yield documented; all four required elicitation protocols compared with semantic-only selection and an audit of speculative/contradictory content.
- **Representations compared:** original pooling, reliability pooling, groundedness pooling, outcome-balanced PCA and required controls evaluated in matched, leakage-safe development folds; selection rule and all alternatives retained.
- **New outcomes tested:** one selected pipeline or declared baseline fallback evaluated once on V120, against predeclared baselines. Unavailable comparisons are marked unavailable, never imputed.
- **Valid scope:** observed-choice reconstruction, topical confounding, incomplete feature applicability, actor-role failure, utility-target uncertainty and causal-mechanism limits are disclosed accurately.
- **Publication-ready:** one coherent appendix draft, claim/evidence table, four principal figures, appendices and exact methods/reproducibility/agent handoff.
- **Budget and tests:** RED → GREEN records, offline replay, full suite pass, request/settlement ledger, and **total incremental spend ≤ $150** with no charges outside authorization.

**Final decision required:** *Proceed to a restricted same-actor task-preference pilot / Proceed with a specific safeguard / Hold for a specified measurement problem*, with the decision tied to the evidence rather than a target R².
