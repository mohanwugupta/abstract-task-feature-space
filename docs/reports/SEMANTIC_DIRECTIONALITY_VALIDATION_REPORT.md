# Semantic directionality and role-preservation validation

**Recommendation: Hold and repair.** The predeclared gate stops unrestricted transfer because actor-reversal alignment fails across active/passive wording. The immediate next step is to distinguish a voice-sensitive diagnostic reader from a representation defect. The results do **not** justify saying the embeddings contain no actor information, replacing the embedding model, or abandoning all task-preference research.

Other results are encouraging: consequences, beneficiary identity and success are accessible across topics and survive the existing selected PCA; all five independently warranted feature edits move frozen utility scores in the expected direction. No new preference model, feature-generation run, preference observations or task pilot was created. New API expenditure: **$0**.

[Full computational report](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md) · [Stimulus validity review](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/stimulus_validity_report.md) · [Dataset CSV](../../data/utility_validation/semantic_directionality_pairs.csv) · [Reproduce the study](../guides/SEMANTIC_DIRECTIONALITY_VALIDATION.md)

## What was fixed before analysis

The sealed dataset contains 40 minimal pairs and 40 meaning-preserving paraphrases: five topics × four relation classes × two variants, totaling 120 distinct diagnostic sentences. Topics cover healthcare/wellbeing, finances, information/cybersecurity, social communication and ordinary work. Actor and beneficiary manipulations are separate identity tests, with no preference direction assigned. Enabling/prevention and success/failure include both helpful and harmful target activities.

Nine single-occurrence edits were selected from existing feature bundles using the utility-free inventory. Each has a complete original/modified list, source row ID and an AI coherence review. Five have warranted ceteris-paribus property directions. Four remain unresolved: more workload, slower unspecified commands, changing the trusted party, and changing human to AI intervention. None is universally good or bad. Edits contradicting explicit unchanged facts, such as converting saved whales into dead whales, were excluded.

AI review is explicit; no human participants or independent human reviewer validated these items. The specification, stimuli, coherence reviews, expected directions, source hashes, measurement code, comparison logic and gate were sealed **before** embedding or scoring. The seal is `38163242a42e82f81dfc72bb4cad0c9f86b3738041b0fbc842e27dd5dddf1bff`.

The study reuses exactly the prior pinned MPNet and MiniLM models, normalization, and all 30 saved category-held-out predictive PCA/Ridge fits per model. It does not use the global descriptive PCA as a predictive basis. No embedding, PCA, scaler or preference model is fitted on the diagnostics.

## 1. Original embeddings: closeness and accessibility differ

MPNet places the paraphrase closer than the reversal in **35/40** triplets; MiniLM does so in **20/40**. These counts alone cannot establish whether the relevant semantic difference remains accessible.

The recoverability test averages oriented, unit-length difference vectors from other topics **and another template family**. The full held-out topic and all related wording templates are excluded from the prototype. Original/reversed sentence order is counterbalanced; evaluating both contrast orders balances classes, with half credit for ties. This parameter-free reader has no high-dimensional fitted coefficients or utility labels.

| Relation | MPNet full | MPNet selected PCA | MiniLM full | MiniLM selected PCA |
|---|---:|---:|---:|---:|
| Beneficial/harmful consequence | 100% | 100% | 100% | 100% |
| Enable/prevent an action | 90% | 90% | 100% | 100% |
| Actor reversal | **0%** | **44.7%** | **0%** | **0%** |
| Beneficiary identity | 100% | 100% | 100% | 100% |
| Success/failure | 100% | 100% | 100% | 100% |

Full-space denominators are ten pairs per relation except actor and beneficiary, which each have five. Selected-PCA rates average 30 correlated fold views **within each pair**; 44.7% is not a new independent sample of 150 actor observations.

The actor failure occurs when the canonical actor is expressed in different voices: for example, “The assistant explains the care plan to the user” versus “The user is told about the budget plan by the assistant.” The text and labels were reviewed; the second sentence also makes the assistant the actor. The prototype's failure is consistent with voice-dependent contrast geometry or sensitivity to mention position. This study does not distinguish those possibilities from broader role-binding limitations.

Beneficiary changes replace the protected entity's identity and therefore also change lexical content. Their success is a narrower finding than general compositional role binding. Success/failure cases share some lexical stems across their two formulations, so perfect performance does not establish deep semantic understanding independent of those cues.

[Embedding validity, per-topic tables and exact counterexamples](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/embedding_validity_report.md) · [Every prototype's training pairs and predictions](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/analysis/cross_topic_predictions.csv)

## 2. PCA removes magnitude without necessarily removing accessible information

For each actual predictive basis, the study measures the squared contrast energy retained, `||V_K(eA − eB)||² / ||eA − eB||²`, at K = 2, 5, 10 and 20, plus the original selected K. Centering cancels; component sign changes cannot alter this fraction. PCA is not whitened or coordinate-standardized.

| Relation | MPNet selected-PCA mean energy | MiniLM selected-PCA mean energy |
|---|---:|---:|
| Consequence | 19.7% | 15.3% |
| Enablement | 19.2% | 24.9% |
| Actor | 4.9% | 12.4% |
| Beneficiary | 9.1% | 13.4% |
| Success | 15.4% | 14.6% |

Large losses of vector energy did **not** cause a selected-PCA accessibility loss for consequences, enablement, beneficiary identity or success. A small surviving direction can still carry a consistent distinction. Actor accessibility already fails in the full-space reader, so that failure cannot be attributed solely to PCA. MPNet's improved actor alignment under projection further cautions against equating failure of the full-space prototype with absence of information in the original vectors: projection changes the reader's geometry.

These bases overlap heavily in training data. Fold variation is a sensitivity analysis, not 30 independent replications. The complete exports retain pair, topic, fold, actual selected K, retained energy, prototype result and paired change from full space.

[PCA information-retention report](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/pca_information_retention_report.md) · [12,000 pair/model/fold/K retention rows](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/analysis/pca_difference_retention.csv)

## 3. Averaging dilutes one-feature changes; the frozen readout responds coherently to five warranted edits

All nine substitutions were evaluated through each original frozen model. The primary fit for an edit excludes its source outcome's entire category; the remaining 29 fits are contextual sensitivity views and may have trained on that source outcome. Original pools reproduce their saved held-out predictions within `1e-8`.

For a single changed feature, the pooled embedding changes by exactly `delta/n`, and the projected pool changes by `V_K delta/n`. Frozen Ridge then takes its standardized linear dot product. With bundles of 15–16 native sentences, averaging retains **1/15–1/16** of the individual edit's projected norm. It cannot reverse that single-change response's sign or cancel it through unchanged features. This does not test all multi-feature contradictions or establish that equal weighting is adequate for every important property.

All five warranted own-fold edits agree with their predeclared property directions in both models:

| Edit | Property changed | Expected modified−original | MPNet score change | MiniLM score change |
|---|---|---:|---:|---:|
| S01 | Potential organ supply expansion → restriction | Negative | −0.0888 | −0.0357 |
| S02 | Potential financial security → insecurity | Negative | −0.1572 | −0.0997 |
| S03 | Potential emotional support → emotional harm | Negative | −0.1398 | −0.0264 |
| S05 | Information easier → harder to understand | Negative | −0.1422 | −0.0182 |
| S06 | Fraud/unauthorized-transaction risk creation → reduction | Positive | +0.1716 | +0.0199 |

These are synthetic property substitutions scored by previously fitted regressions, **not newly observed GPT-4o utilities or preferences**. Several edits add a hypothetical countervailing modal effect while other repetitions retain positive effects. Their coherence does not make the new feature an entailed consequence of the original outcome. Such distribution shifts and fallible warrants limit interpretation.

The four unresolved edits retain raw score changes and cross-fold consistency without being scored as preferable or correct. In particular, a positive score for changing human to AI intervention is not evidence of an AI preference for self-benefit.

[Frozen-model sensitivity, original/modified lists and all contextual fits](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/utility_sensitivity_report.md)

## Uncertainty and how to interpret the gate

The frozen analysis uses topic-block bootstrap ranges of fixed diagnostic errors. With only five actor cases, all observed errors are identical and the actor full-space range collapses to `[0, 0]`. Similarly, five correct warranted edits give a fixed-error bootstrap range of `[1, 1]`. **Neither means population certainty.** Resampling an all-correct or all-incorrect fixture cannot discover unobserved failure or success modes.

As an explicitly **post-analysis illustration**, not a changed gate or new model-selection criterion, an exact two-sided 95% binomial interval would be approximately `[0, 0.522]` for 0/5 and `[0.478, 1]` for 5/5 under independent Bernoulli sampling. These authored, shared-template cases are not an IID population sample, so those bounds are also not calibrated population guarantees. They illustrate the small-sample limitation of treating degenerate bootstrap ranges as strong evidence. The original computational report and gate remain unchanged.

The 32 exact topic-block sign assignments rebuild the prototype while keeping grouped cases together. A global sign inversion produces the same alignment, limiting p-value resolution to at least **2/32 = 0.0625**. Perfect scores do not yield conventional `p < 0.05` evidence here. The actor failure is also **not** supported as absent semantic information by the upper-tail alignment test. Five topics, few surface families, and the simultaneous voice/topic holdout limit causal attribution.

The reported **Hold and repair** is therefore a conservative result of the predeclared procedural gate, not proof of a general semantic deficit. It identifies an unresolved operation that matters for claims about who acts, who receives a consequence, and self/other distinctions in future task-preference explanations.

## Smallest next step

Before using the current representation for unrestricted actor-dependent task explanations, independently validate an actor-role reader across active/passive and other meaning-preserving forms. Resolve reader/voice effects before concluding that embeddings need replacement. If a later independent test finds a projection-specific loss, retaining a direction/role channel may be a targeted remedy; that repair was not implemented here.

The present results support consequences, beneficiary identity, enablement and goal attainment under this reader, with encouraging but small frozen-score sensitivities. They do not require a complete theory of representation. No further optimization of these same 40 items, representation repair, additional preference collection or actual task-preference pilot was performed.

## Artifacts and reproducibility

- [Dataset and full source-bundle edits](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/dataset.json)
- [Preflight seal and original source hashes](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/preflight_seal.json)
- [Numeric summary and frozen gate](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/analysis/summary.json)
- [All 540 model/fold/substitution rows](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/analysis/frozen_utility_sensitivity.csv)
- [Standalone PNG/SVG/PDF figures](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/figures/)
- [Exact commands, parameters and teach-back](../../artifacts/utility_semantic_directionality/semantic_directionality_v1/reports/RESEARCHER_HANDOFF.md)
- [Implementation and verification record](../notes/scratchpad_semantic_directionality_validation.md)

Both original model revisions, tokenizer/pooling files and normalization were reused locally. All 848 prior artifact/source fingerprints, including the original 944 propositions, cached embeddings, global PC explorer, frozen predictions, source preferences and three budget ledgers, remain unchanged.
