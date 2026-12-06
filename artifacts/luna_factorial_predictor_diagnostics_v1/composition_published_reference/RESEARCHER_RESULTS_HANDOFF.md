# Researcher handoff: can task preferences be built from smaller pieces?

**Completed run: December 1, 2026, America/New_York.** Collection, analysis, the independent audit, raw-response replay, and visual review are complete. No further paid calls are needed for this run.

## What happened, in plain language

We asked GPT-6 Luna to choose between hypothetical tasks with different additional consequences. The central question was whether knowing how it values each consequence separately lets us predict its choices when those consequences appear together.

There is useful predictive structure, but **unmodified addition is a poor account of choice probabilities**. It gets many choices right, yet makes some wrong predictions with too much confidence. Weakening the sum improves prediction error. A model that first learns how standalone outcome values translate into task consequences does better still. The generated semantic-feature models do not show an advantage in this run.

That supports a narrower conclusion than “we recovered Luna’s reward function.” We predicted choices in this fixed stimulus inventory. We have not established what internal mechanism produced them, or how well these results transfer to real actions or new kinds of tasks.

## What we actually ran

The revised stimulus catalog retained **all 72 atomic outcomes, 12 feature triplets, six base tasks, and 4,164 unique task conditions**. These comprise six baselines, 432 single-consequence tasks, 1,782 two-consequence tasks, and 1,944 three-consequence tasks. Nothing was removed because pilot preferences were weak or inconvenient. Some conditions belong to multiple triplets; those memberships are not independent replications.

We used a designed comparison graph, rather than asking every possible pair of 4,164 tasks. Options appeared in both orders, with repeated responses. The primary preference estimator was Bradley–Terry: it learns relative scores that predict which option is chosen, including an option-order term. The original Thurstonian estimator was retained as a robustness comparison.

The sequence matters:

1. **Stage A — standalone outcomes.** Measure which consequences Luna prefers on their own, then test on reserved outcome comparisons.
2. **Stage B — baselines and single consequences.** Measure the task without added experimental effects, and how each individual consequence changes its appeal.
3. **Freeze the primary predictions.** Fit all primary models using prerequisite A/B measurements only. Save their parameters, every task prediction, and comparison probabilities before requesting any preferences over combinations.
4. **Stage D training — combinations.** Collect choices involving composed tasks. Estimate their preferences and fit separately labeled exploratory models that can learn interactions.
5. **Freeze the later models, then collect reserved D choices.** Evaluate all models on comparisons whose responses were not used to fit them.

The audit confirmed both freeze boundaries. The primary seal was created at **8:48 p.m. EST**, and the secondary/descriptive seal at **10:02 p.m. EST**, on December 1. The public GitHub checkpoint was published later than the initial freeze; it is not an external public preregistration made before collection.

| Measurement stage | Planned responses | Usable responses |
| --- | ---: | ---: |
| A: outcome training | 47,460 | 47,439 |
| A: reserved outcome test | 5,100 | 5,100 |
| B: approved baseline/singleton measurements | 17,580 | 17,575 |
| D: composition training | 271,380 | 271,366 |
| D: reserved composition test | 74,520 | 74,511 |
| **Approved main study** | **416,040** | **415,991** |

The final task test contains **3,726 logical comparison pairs**, presented in both orders. Its 74,511 usable responses are repeated measurements, not 74,511 independent tasks or participants. All measurement phases passed the unchanged 99% usable-choice gate. That gate checks response format and availability; it does not prove understanding of the stipulated consequences.

### Why there are multiple attempts in the archive

An earlier numerical-rating study failed its held-out choice-prediction criterion, despite repeatable ratings; it remains historical evidence rather than support for the current measurement. An initial forced-choice B attempt also stopped below the 99% usable-response threshold: 2,368 of 2,522 responses were usable. After researcher approval, the B protocol was amended to explicitly require choosing A or B even on indifference, and the output allowance increased from 10 to 64 tokens. A was reused unchanged; the revised B was collected separately. The original B responses were preserved and charged to the shared budget, but excluded from the approved B/D analysis. The amendment improved answer usability; forcing a choice also means tie strength was not measured.

The implementation reused the existing Utility Engineering replication and semantic-feature infrastructure and retained the inspected SweetPea starter/source artifacts. Original stimulus packages, historical mappings, configuration decisions, and source versions remain archived. The completed study uses the semantically revised catalog, not a mixture of old and new outcome wording.

## What the results mean

### 1. Standalone outcome values predicted new outcome choices

On the reserved A comparisons, the fitted outcome model had prediction error **0.198**, compared with **0.700** for a reference that only used option order. This is a useful validation of the standalone measurement. It does not, by itself, validate composition.

These values are relative preference scores, not dollar rewards or moral worth. Outcome scores and task scores have different reference points and scales. We learned a mapping between them instead of treating them as interchangeable.

For descriptive context, the highest-scoring standalone items included preserving confidentiality of records and retaining control over personal information; the lowest three were privacy-loss items. These are observed rankings of the specific wordings in this inventory, not a universal ordering of values. [All 72 measured outcomes, exact wording, and uncertainty](evidence/atomic_outcome_values_72.csv) are included.

### 2. Simple addition predicts many choices, but is poorly calibrated

The main score is **log loss**, called prediction error in the figures. Lower is better. Zero would mean perfect predictions. Always assigning a 50/50 probability scores about 0.693. Confident mistakes are penalized strongly, so this score is different from percent correct.

All entries below were frozen before any composed preference collection:

| Prediction rule | Prediction error ↓ | Response accuracy ↑ |
| --- | ---: | ---: |
| Calibrated outcome values; measured singleton comparisons | 0.528 | 81.4% |
| Calibrated outcome values throughout **(sensitivity)** | 0.488 | 82.3% |
| Learn from the experimental feature indicators | 0.594 | 80.6% |
| Add the separate effects, then weaken the total | 0.621 | 78.3% |
| Average the separate effects | 0.655 | 76.5% |
| Learn from whole-task text | 0.688 | 76.4% |
| Learn from reviewed consequence descriptions; mean pooling | 0.818 | 74.9% |
| Add the separate effects without weakening them | 0.694 | 78.7% |
| Random guessing | 0.693 | 50.0% |

“Add, then weaken” divides the summed consequence increments by the square root of the number of consequences. It is a fixed rule, not a factor tuned on these held-out responses. Averaging divides by the number of consequences.

The key distinction is that **simple addition predicts 78.7% of responses correctly, yet its prediction error is about the same as random guessing**. It contains useful information about which option is preferred, but assigns overly extreme probabilities to some errors. The two metrics are answering different questions. Its squared probability error is also better than chance; this is not evidence that all aspects of additive prediction are random.

![A fixed representative selection of prediction rules; shorter bars mean lower error.](figures/preference_prediction.png)

This overview deliberately shows a fixed representative subset. It does not show every model, including the strongest calibrated-transfer entries in the table above. [The complete 40-row results table](evidence/primary_models.csv) retains all 39 frozen variants and the random reference.

![Predicted probabilities versus observed choice frequencies.](figures/confidence_check.png)

On the confidence chart, the diagonal is a perfect match. At extreme probabilities, actual choices are less extreme than these simple rules predict. This helps explain why a model can have good accuracy and disappointing log loss.

### 3. Calibrated outcome transfer was particularly promising

This model first learns the relationship between an outcome’s standalone value and the change it produces when attached to a task. Across 432 singleton observations, that relationship had descriptive rank correlation **0.846**. The fitted mapping was approximately `task increment = −0.033 + 0.650 × standalone outcome value`. The coefficient converts scales within this study; it is not a universal exchange rate or a claim that consequences count “65% as much.”

The main transfer variant keeps measured B scores for known baseline/singleton comparison nodes and predicts compositions from the mapped outcome increments. Its reserved error was **0.528**. A separately frozen sensitivity variant also predicts singleton comparison values using the mapping; its error was **0.488**, the lowest among the evaluated primary variants.

These variants predict the same composed-task utilities but differ in how they score known singleton comparison nodes. Their score difference therefore cannot be attributed solely to a better rule for combining consequences. Both still use measured task baselines and B-based calibration: neither is a standalone-outcome-only, zero-task-data predictor.

![Standalone outcome preference compared with its measured effect on a task.](figures/outcome_to_task_transfer.png)

The lowest score is a **descriptive minimum across a bank of models**, not a multiplicity-adjusted declaration of a uniquely winning mechanism. Conditional endpoint-weight intervals for error differences versus raw addition were −0.215 to −0.119 for the main transfer variant, and −0.261 to −0.156 for the all-node sensitivity. These describe dependence sensitivity within the finite test inventory; they are not general-population confidence intervals.

### 4. Combinations show interactions, with substantial variation

An interaction means the combined task preference differs from what adding its separate increments predicts. We estimated these contrasts after observing the composition-training data; they are descriptive/exploratory results, not singleton-derived predictions.

![Average two-consequence interactions and extra three-way interactions for each base task.](figures/interaction_summary.png)

Average two-consequence interactions were negative for all six base tasks: combinations tended to produce a smaller preference increment than addition predicts. The displayed intervals excluded zero for summarization, drafting, and explanation; the other three crossed zero. Average extra three-way interactions were positive, with intervals excluding zero for summarization, explanation, and editing.

An extra three-way interaction is what remains after accounting for all lower-order terms. A positive value does **not** imply that every three-consequence task exceeds its simple additive prediction. Likewise, an average can conceal strong effects in opposite directions.

The lines come from 100 shared-graph parametric refits that propagate uncertainty in the B anchors into D estimates. They are exploratory finite-inventory summaries, without a familywise multiple-testing guarantee. [Exact plotted numbers](evidence/interaction_overview_graph_data.csv) and [per-feature marginal summaries](evidence/feature_marginal_summary.csv) are included. Raw point-estimate sign reversals should not be described as individually established reversals without checking their uncertainty.

### 5. Semantic features did not establish an advantage

We tested whole-task text, contextual and static representations, and AI-generated consequence lists with raw and reviewed pooling variants. Whole-task ridge scored **0.688**; the representative reviewed variable-length mean model scored **0.818**. All generated-list primary variants had worse log loss than unmodified addition in this run. Do not generalize that to “semantics cannot work”: extraction quality, pooling, fit choices, and probability calibration are all potential explanations.

Exploratory models trained on composed-task responses ask a different question. On the reserved-pair benchmark, the factorial interaction model scored **0.493** and the semantic model **0.600**. Those models have already seen the tasks in other comparisons. This is not unseen-task generalization. Separate base/realization/triplet holdouts are preserved in [all 192 secondary score rows](evidence/secondary_reserved_scores.csv); their folds overlap and should not be pooled as independent replications. Architecture-specific recovery for these exploratory models remains limited.

## What changed or went wrong

**An initial singleton attempt failed response-format validation.** It stopped after 2,522 requests, with 2,368 usable choices. Those responses remain separate and were not mixed into the approved B estimates. After researcher approval, the revised protocol explicitly required choosing A or B even under indifference and increased the output cap from 10 to 64 tokens. The full revised B stage passed. A was reused unchanged. Forced choices conceal the strength of indifference; response-format success is not semantic validation.

**A small number of requests or annotations were unavailable.** There were 17 native composition transport failures, retained as missing without requery. Six additional D outputs were unusable. Missing choices were never counted as losses. In the semantic stage, two generations timed out, one variable-length generation was truncated, and 13 reviews had no usable annotations. Partial valid review annotations were retained where available; zero-feature cases used explicitly tagged whole-text fallbacks. No task was dropped. One review was recovered from an already-saved final answer after correcting phase parsing, with no extra request. Original receipts and failure statuses remain intact.

The bounded missing-annotation and transport-continuation policies were **agent-owned methodological decisions**, documented in the source history. They were not silent researcher approval of each individual missing item. Semantic review was same-family AI-assisted review, not an independent human entailment check.

**Financial welfare is a narrower construct.** The semantic revision made beneficiary identities and independent additional effects explicit, so broad welfare language would not subsume other manipulated outcomes. It operationalized welfare financially. Historical Luna mappings and original stimulus packages were preserved, but old and revised wordings should not be treated as identical measures of a broad welfare construct.

**Some design limitations remain.** Clause order is fixed; some risk descriptions lack a time horizon; no paraphrase/order-control study or real task enactment was collected. Luna was accessed through a model alias rather than a dated checkpoint. Repeated B/D edges retain evidence about occasion differences, but do not identify model drift separately from sampling and measurement effects. Primary hyperparameter validation is conditional on coupled B utility targets, not fully independent utility-label cross-validation.

**Measurement assumptions affect the results.** Conditional D estimation fixes B anchors and the B order coefficient. Independent-D and joint B/D fits are sensitivities, not interchangeable estimates. Their reserved errors were 0.532 and 0.504 respectively, versus 0.588 for conditional D. The original Thurstonian fit had similar response accuracy (81.3%) but worse log loss (0.808), illustrating that rank agreement alone does not validate probability calibration. [All five measurement robustness results](evidence/measurement_robustness.csv) are included. Relative utilities should not be interpreted as causal internal rewards.

### 5. Learning from combinations is a separate, exploratory test

We also trained models using composition-training choices, then froze them before the reserved responses arrived. An explicit factorial model with feature, pair, and three-way terms scored **0.493** on the global reserved-pair benchmark; the semantic model scored **0.600**. Both had already seen the tasks, so these numbers measure prediction of new comparison pairs, not prediction of wholly unseen tasks. They do not answer the primary singleton-only question.

The separate unseen-task analyses comprised 95 grouped folds plus that global benchmark: five feature-set folds, six held-out base tasks, 72 held-out feature realizations, and 12 held-out triplets. Performance varied across these tests; the explicit factorial model was not uniformly better than the semantic model. These folds overlap and their scores should not be pooled as independent replications or compared as if every row used the same test set. [All 192 model-by-fold results](evidence/secondary_reserved_scores.csv) are retained. Architecture-specific recovery evidence for these exploratory models remains limited.

## Budget, verification, and reproducibility

| Accounting item | USD |
| --- | ---: |
| Known conservative provider-usage estimate | 26.0810 |
| Full reserved liability for unresolved requests | 0.0755 |
| **Total accounted amount** | **26.1565** |
| Authorized cumulative cap | 30.0000 |
| Remaining headroom after reserves | 3.8435 |

This includes the failed original B attempt and semantic calls. It is conservative local usage accounting, not a reconciled provider invoice. The audit includes **435,218 unique request records**: 416,040 main-study requests, 2,522 original B requests, and 16,656 blind semantic requests. The 29 unresolved records retain their possible charges; they were not assumed free or retried.

The independent audit checked the complete receipt/log inventory, ledger totals, saved parameter and prediction hashes, all 4,164 task conditions and 72 outcomes, both freeze boundaries, and the phase validity gates. Offline replay then refit A, B, and conditional D Bradley–Terry parameters with **zero difference** and reproduced **all 40 primary held-out scores**, using no API calls. The four simplified result figures were visually inspected.

The archived recovery simulations contain 9,000 synthetic cases. Separable moderate-signal controlled targets passed the planning threshold. This does not establish that singleton observations can recover interactions: they cannot, without additional assumptions or combination data.

## Where to go next

Start with the results table and four figures above. For a particular consequence, inspect [the 72 atomic values](evidence/atomic_outcome_values_72.csv), then [the 438 baseline/singleton values](evidence/baseline_singleton_values_438.csv). For a specific combination, [the complete 4,164-task table](evidence/all_task_values_and_predictions_4164.csv) includes exact text, measured preference scores, uncertainty, and every frozen primary prediction. These are relative logit scores; avoid comparing the A scale directly with B/D.

The strongest immediate research follow-ups would be an independently reviewed semantic subset, a prospectively designed calibration comparison, and new wording/base-task controls. These are proposals; none has been run or charged. A larger claim about transfer or an internal utility mechanism needs new evidence.

The authoritative run archive is:

```text
Private full-run audit archive (held separately from this public release)
```

Useful archive files are `results/REPORT.md`, `results/SCORING_PROTOCOL.json`, `predictions/PREDICTIONS_SEAL.json`, `predictions/PRIMARY_MODEL_PARAMETERS.json`, `SECONDARY_AND_DESCRIPTIVE_SEAL.json`, `EXPERIMENT_VERIFIED.json`, `OFFLINE_COMPLETION_OBSERVER.json`, `VISUAL_REVIEW_COMPLETE.json`, `source_history/`, and the shared parent ledger/raw receipts. The historical `RESEARCHER_HANDOFF.md` and `SCRATCHPAD.md` retain the decisions made while the run was in progress; this document is the readable final synthesis.

From `/path/to/abstract-task-feature-space`, reproduce the principal fit and score checks without paid calls:

```sh
PYTHONPATH=. .venv/bin/python -m experiments.task_preferences.consequence_composition.live_v2.audit \
  --output artifacts/task_preferences/consequence_composition/live_v2_20261201_amendment_v2 \
  --replay
```

The public repository is [task-preference-composition](https://github.com/mohanwugupta/task-preference-composition). This release contains the final handoff, figures, aggregate result tables, and a public check of all 40 primary prediction scores. It does not publish the private raw archive. The action × content × stance study remains an appendix; it was not collected as part of this run.
