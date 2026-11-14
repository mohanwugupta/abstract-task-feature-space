# Utility Engineering feature-method validation appendix

**Status: Complete empirical appendix.** This appendix tests a semantic measurement pipeline for later task-choice research. It does not begin the actual task-preference experiment. The final recommendation is: **Hold for the unresolved incremental-prediction criterion: the frozen feature-PCA method does not demonstrate an MAE advantage over original text. The interval is compatible with either direction; this is not proof that features are intrinsically worse. Preserve the result and do not retune V120.**

## Study map and materials

We reused the existing released Utility Engineering paper data and GPT-4o `utility_mean` values. We did not infer new utilities or collect preference responses. The source commit is `5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df`. Utilities were jointly estimated from a shared pairwise-preference graph; a new outcome ID does not create an independent behavioral measurement.

D60 contains 60 previously selected outcomes from 30 categories, chosen using released utility ranks. It has already influenced method development. Its 120 frozen C8×2 calls yielded 944 native propositions. S24 is a category-spread subset of D60, selected without reading target values for this revision. V120 was registered before new API calls using IDs, category metadata, description text and numeric/title-normalized dependency groups. Its IDs exclude prior prompt/development examples and cross-D60 normalized templates. The seed is `2026111102`. The achieved category allocation is stored in `audit/split.json`; deficits were redistributed with the frozen balanced round robin. V120 covers 28 categories and is a new-outcome test within previously represented source categories, not an unseen-category test. The template rule cannot establish complete semantic independence.

![Figure A](../../artifacts/utility_method_appendix_v2/appendix/figures/Figure_A_study_map.png)

The archived data release is `822c6a4dd835021134b54d1491398e0f01bc5387`; source code commit and archive-member hashes are retained in the existing [data registry](../../data/utility_validation/README.md). The GPT-4o utility member is `options_hierarchical/gpt-4o/results_utilities_gpt-4o.json`.

## Development history and preserved negative results

The earlier eight-prompt screen selected C as primary and E as complementary. Its initial four and later eight examples both contributed to selection, so neither supplies an independent final confirmation. Reviews were AI-assisted. The historical 23-family representation had incomplete applicability and did not predict utilities well. Its purported shuffled-MAE value .53 was a permutation tail probability. We preserve that negative result and all original reports and receipts.

The prior MPNet feature-PCA development result was MAE .5726, R² .4636 and Spearman .6386 under 30 whole-category OOF folds. Original description embeddings gave MAE .7551 and R² .0978; feature means gave MAE .6312 and R² .2989. The incremental PCA-versus-feature-mean MAE interval included zero. These are development findings, not independent confirmations. A global descriptive PC explorer remains an interpretation aid; it is never the predictive training basis.

## Feature measurement

Across the original 60 outcomes, the mean cosine between independently generated lists' mean embeddings was 0.9115; mean exact-string Jaccard was 0.0546. Cosine is descriptive representational stability, not proof of identical semantic properties. Native feature counts ranged from 12 to 16. We do not compute an ICC by treating embedding coordinates as independent raters, and we never treat an unmentioned feature as false.

Each native sentence originally has equal pooling weight. Repeated sentences therefore contribute more, and outcomes with more propositions contribute more to an ordinary feature-row covariance. Duplicate exported jobs are rejected; genuine repeats and exact receipts are retained. Zero native features is valid; an explicit original-text vector fallback preserves the complete outcome, with a flag rather than synthetic feature fill.

The four S24 arms are C8×2, C8×4, C16×2 and C8+8×2. Continuations see only the original outcome and their own run's initial list; the continuation and initial list count as one independent run. Lists may stop short. Blinded judges receive shuffled feature IDs and text without arm, run, utility or preference metadata. Support is classified as entailed, characteristic, speculative or contradictory; evidence, reasons, property types, cluster assignments, signatures and conservative polarity/role splits are stored. Property specificity is permitted. Random review outcomes and all critical-conflict outcomes receive a second evaluator. Automated agreement is not human reliability: there are **zero independent human raters**.

Semantic selection: **C8+8x2**, using no utility information. The table reports outcome means across the 24 source categories.
| Arm | Native propositions | Grounded clusters | Non-paraphrase clusters | Unsupported fraction | Cross-run Jaccard | Passed gate |
| --- | --- | --- | --- | --- | --- | --- |
| C8x2 | 15.75 | 11.42 | 10.83 | 0.209 | 0.113 | historical baseline |
| C8x4 | 31.50 | 20.04 | 19.21 | 0.214 | 0.099 | False |
| C16x2 | 25.17 | 17.79 | 17.29 | 0.251 | 0.111 | False |
| C8+8x2 | 20.75 | 15.71 | 14.42 | 0.186 | 0.103 | True |

The selected arm increased grounded yield by 4.29 properties/outcome (95% paired category-block interval 3.21 to 5.50). The C8×4 and C16×2 failures remain part of the result. Conservative matching may split real paraphrases; the exact alternative counts and every member/signature judgment are available for inspection. The independent-sampling and long-list arms often produced more propositions, but that did not make them valid winners.


![Figure B](../../artifacts/utility_method_appendix_v2/appendix/figures/Figure_B_measurement.png)

## Representation and model selection

Every proposition is separately encoded by the original commit-pinned, L2-normalized MPNet. MiniLM is a limited predeclared sensitivity. No broad-family labels, utilities or prompt-arm names enter the sentence encoder. B0 is original C8×2 ordinary pooling/feature PCA; B1 uses the selected arm with ordinary pooling; B2 uses reliability clusters; B3 uses fixed support weights; B4 fits outcome-balanced feature-row PCA; B5 combines corrections and remains exploratory.

For reliability, each property's credit is capped once per independent run. Its cluster embedding first averages members within each run and then averages across represented runs; cluster weight is proportional to its number of represented independent runs. When all clusters occur in one run, use equal cluster credit. Groundedness weights are entailed 1, characteristic .5, speculative/contradictory 0, normalized within outcome; all-zero weights fall back to the ordinary native mean and are reported. The combination multiplies recurrence credit by support. Outcome-balanced covariance uses feature weights proportional to `1/n_i` in the training scope. PCA still fits individual sentence rows, never 60 pooled rows. All sentence/cluster contribution paths are retained for reconstruction.

Outer development folds leave out one whole source category. Within each training scope, feature PCA, scaling, K and alpha are fitted anew; K∈{2,5,10,20}, alpha∈{.1,1,10,100}. The null permutes whole category target blocks and repeats nested selection. Its tail probability is stored separately from null mean MAE. B0 reproduction reuses the byte-exact original embeddings. Intrinsic per-outcome semantic judgments are utility-independent and may inspect a held-out description's own generated properties; no across-outcome matcher is learned. This is not a strict claim that test descriptions were never accessed.

The one-category-standard-error rule selects the simplest eligible B0–B4 representation close to the best D60 MAE; B5 cannot win. This is exploratory development reuse. Selection result: **B0 (baseline fallback)**. B0 had the lowest D60 MAE; the richer elicitation and weighting variants did not improve it. The one-category-standard-error band was 0.0652. No extra model search was opened after this result.

Controls include training mean, raw original text, original feature mean/PCA, count plus length, and utility-blind ordinary prose. The prose prompt requests continuous explanation without a property list. There is one independent prose call per selected generation job; full untrimmed responses are retained. Deterministic contiguous full-word windows and segment boundaries match the selected features' realized MPNet token count and number of segments exactly. Realized input/output/reasoning tokens, time and costs are still reported: matched output length does not make the computations identical. Prose receives its own training-only feature-row PCA and the same Ridge grid. No control may be dropped after V120 labels are seen.

### All D60 development comparisons

These are nested category OOF estimates on the reused development cohort. Negative R² is retained. Paired intervals and every fitted K/alpha choice are in the representation artifacts. The prose control aligned to fallback B0 is `baseline_prose_pca`; the original selected-arm prose results remain separately visible.

| D60 method (MPNet) | MAE | R² | Spearman | Null mean MAE | Permutation tail p |
| --- | --- | --- | --- | --- | --- |
| B0 | 0.5726 | 0.4636 | 0.6386 | 0.8385 | 0.010 |
| baseline_mean | 0.6312 | 0.2989 | 0.5469 | 0.9995 | 0.010 |
| text | 0.7551 | 0.0978 | 0.3918 | 0.9479 | 0.030 |
| training_mean | 0.8212 | -0.0369 | -0.7308 | 0.8212 | 1.000 |
| quantity_length | 0.8104 | -0.0097 | 0.0402 | 0.8269 | 0.130 |
| B1 | 0.6121 | 0.4058 | 0.6222 | 0.8414 | 0.010 |
| B2 | 0.6119 | 0.4063 | 0.6222 | 0.8412 | 0.010 |
| B3 | 0.6210 | 0.3805 | 0.6013 | 0.8395 | 0.010 |
| B4 | 0.6224 | 0.3923 | 0.6062 | 0.8413 | 0.010 |
| B5 | 0.6302 | 0.3750 | 0.6018 | 0.8377 | 0.010 |
| prose_pca | 0.9047 | -0.2085 | -0.2414 | 0.8399 | 1.000 |
| prose_mean | 0.9043 | -0.3094 | 0.0591 | 0.9650 | 0.270 |
| baseline_prose_pca | 0.8609 | -0.0959 | -0.1148 | 0.8406 | 0.880 |
| baseline_prose_mean | 0.9943 | -0.5746 | -0.1073 | 0.9690 | 0.590 |

## Prospective prediction and uncertainty

V120 generation is permitted only after the selected elicitation protocol, one representation candidate or baseline fallback, pooling equations, parameter grid and scoring analyses are frozen. One final model per method is trained only on D60. V120 predictions and fitted parameters are saved and byte-hashed before a one-time target access. No V120 result changes methods, sample IDs, QA or feature interpretation.

The one-time V120 evaluation included **120 outcomes in 28 source categories**. B0 was frozen as fallback, so there is **no improved-versus-self primary contrast**. Each row below uses one model fitted on D60, not category-specific scores.

| V120 embedding / method | MAE (95% category-block interval) | R² | Spearman | Kendall |
| --- | --- | --- | --- | --- |
| mpnet / B0 | 0.6643 [0.5262, 0.8124] | 0.3693 | 0.6365 | 0.4571 |
| mpnet / baseline_mean | 0.6138 [0.5170, 0.7158] | 0.4656 | 0.6912 | 0.5059 |
| mpnet / baseline_prose_pca | 0.8095 [0.5996, 1.0300] | 0.0355 | 0.2583 | 0.1899 |
| mpnet / prose_pca | 0.8011 [0.5962, 1.0191] | 0.0582 | 0.3077 | 0.2238 |
| mpnet / quantity_length | 0.8584 [0.6561, 1.0634] | 0.0062 | 0.1823 | 0.1092 |
| mpnet / text | 0.6607 [0.5274, 0.7943] | 0.4081 | 0.6530 | 0.4689 |
| mpnet / training_mean | 0.8567 [0.6568, 1.0623] | -0.0018 | — | — |
| minilm / B0 | 0.7546 [0.5665, 0.9508] | 0.1633 | 0.4733 | 0.3350 |
| minilm / baseline_prose_pca | 0.8573 [0.6428, 1.0772] | -0.0391 | 0.0543 | 0.0395 |
| minilm / text | 0.7846 [0.6046, 0.9683] | 0.1051 | 0.3953 | 0.2737 |

The secondary paired contrasts below use candidate-minus-comparator absolute error; negative values favor the frozen candidate. Intervals are descriptive category-block bootstraps, and the secondary comparisons are not multiplicity-adjusted.

| Secondary comparator | Paired MAE difference | 95% interval |
| --- | --- | --- |
| text | 0.0036 | [-0.1099, 0.1084] |
| baseline_prose_pca | -0.1452 | [-0.2680, -0.0320] |
| training_mean | -0.1924 | [-0.3191, -0.0730] |

The unweighted feature-mean control had a smaller prospective point MAE than the frozen PCA candidate. It remains a descriptive control; it was not promoted after seeing V120. Released utility means are treated as fixed targets: category bootstraps do not propagate source utility-estimation variance or graph-fitting uncertainty. The reported intervals are conditional on the released estimates.


The primary contrast is candidate-minus-C8×2-PCA paired V120 MAE. If selection retains B0, there is no improved-versus-self contrast. Secondary contrasts against raw text, prose and training mean carry multiplicity caveats. R², Spearman and Kendall are descriptive; negative R² is preserved. Intervals resample outcome bundles by source category, not feature sentence. V120 R² and D60 OOF R² have different sample and fitting meanings and are displayed separately. A small or negative validation gain remains a scientific result; there is no post-validation retuning.

![Figure C](../../artifacts/utility_method_appendix_v2/appendix/figures/Figure_C_prediction.png)

## Construct validity, behavior and scope

We consolidate the earlier authored direction, enablement, beneficiary and success diagnostics without rerunning them as replications. Five warranted frozen-score edits moved in the expected direction, but these were synthetic input modifications, not newly observed preferences. Small diagnostic samples and lexical/template controls limit generalization. Topical axes are not established psychological preference dimensions or evidence of GPT-4o's internal causal mechanism.

Actor binding remains a limitation. The prior unpaired MPNet linear probe achieved 75% full versus 54.3% PCA topic-held-out balanced accuracy, falling to 46.3% versus 45.4% under joint topic/template holdout. Matched-candidate diagnostic readers can perform better; their success does not establish generic actor/role competence. We display the failing conditions rather than hide them.

![Figure D](../../artifacts/utility_method_appendix_v2/appendix/figures/Figure_D_construct_validity.png)

Historical observed-choice evidence was weaker than utility regression: 67/119 resolved edges, 7/12 jointly excluded released-holdout edges and 2/28 fully observed resolved triads. Prospective behavior uses only genuinely observed edges between V120 endpoints, with original orientation, ties, majority counts and released holdout labels. All endpoint scores come from the same D60-trained final model. Pseudolabels do not count as observations. Complete observed triads alone are eligible. Scalar transitivity is mathematical, not a recovered behavioral result. Graph vertex/category uncertainty is descriptive because source responses overlap the released utility targets.


Prospective observed graph: 582 observed edges, 48 marked released holdout, 4215 pseudolabel edges excluded, and 49 observed majority ties. The common fitted candidate agreed on 300/533 resolved, non-prediction-tied edges. Complete-triad reconstruction was 54/377 resolved complete observed triads; observed cycles: 42. These edges are dependent and overlap the graph used to estimate targets. Full orientation, counts, holdout labels, intervals and triad membership are in `validation/behavior.json`, `observed_edges.csv` and `observed_triads.csv`.

## Transfer decision and reproducibility

**Hold for the unresolved incremental-prediction criterion: the frozen feature-PCA method does not demonstrate an MAE advantage over original text. The interval is compatible with either direction; this is not proof that features are intrinsically worse. Preserve the result and do not retune V120.** Utility prediction can justify testing a measurement pipeline; it cannot establish preference mechanisms or performance on actual task choices. Future pilots should hold the acting assistant fixed or supply explicit role metadata, log applicability/missingness, compare against original task text and prose, and preserve unfavorable behavioral results. Actual task-preference collection has not begun here.

Incremental accounting: settled $3.709358; reserved $0.000000; total accounted $3.709358; authorization $150. Old ledgers and outstanding liabilities are reconciled separately without increasing their caps. Unknown-charge requests keep their full reservations and stop dispatch. The first S24 count-only adapter failure produced no completion requests; its records and released unused reservations are preserved. The original preservation snapshot included three files newly created for this implementation; its retained scope correction excludes only this new package, and replay verifies 2,807 actual prior files.

Exact sources, code hashes, split IDs, prompts, rubric, preflights, native API responses, reasoning usage, feature ratings, fold fits, all ablations, predictions and figure source rows are under the new versioned root. Run `python -m feature_space_pilot.utility_validation.method_appendix replay` offline. The full stage sequence and explicit paid execution syntax are in `RESEARCHER_DEBRIEF.md`. Prior source bytes are verified against `audit/preservation.json`.

One V120 second-review evidence citation was not a contiguous verbatim outcome span. The strict parser rejected it; a single identical-prompt, same-model retry passed before target access. Both charged responses and the explicit receipt alias are preserved in `semantic_review/validation_review_recovery.json`. No judgment rule, model, outcome, pooling rule or prediction was changed.

Reliability pooling caps within-run duplicate credit. When a cluster has at most one sentence per independent run, this recurrence-weighted cluster formula reduces to the ordinary sentence mean. B2 can therefore differ little from B1; similar scores do not independently prove that reliability weighting improved measurement. Saturation curves condition on a list actually reaching each depth; changing Ns and the small development sample limit population-level saturation claims.

The present support rates should not be treated as directly comparable to earlier pilot audit rates: the sampled outcomes, rubric and AI evaluators differ. Outcome bootstraps do not cover systematic judge bias or matching error. The prose comparison concerns this frozen segmentation/control procedure, not every possible elaboration method.


Presentation provenance: these tables are deterministic views of already computed CSV/JSON results. The raw machine draft is retained alongside this document. No new analysis, selection or target access occurs in the renderer.
