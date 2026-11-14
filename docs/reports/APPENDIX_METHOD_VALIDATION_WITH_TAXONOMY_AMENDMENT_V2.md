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


---

# Semantic properties contributing to fitted utility predictions: taxonomy amendment v2

This amendment replaces the **interpretive taxonomy section** for current use. The completed v1 taxonomy, its figures, contributions, code and integrated appendix are preserved as historical artifacts. No predictive result is replaced: original paper GPT-4o utility means, models, D60 folds, V120 evaluation, negative results, recommendation and budgets remain unchanged. This run reaggregates existing sentence contributions and makes no API calls, embeddings, preferences, utility estimates or fitted models.

## Audit of the original taxonomy

The original 12-theme scheme separated several dimensions and preserved raw sentences, residuals and a coding seal, but did not supply an adequate inductive derivation, full inclusion/exclusion codebook or literature rationale. Its “corpus-derived” description was too strong without those records. The PRD's examples were brainstorming suggestions, not an established ontology. The old theme names and their plausibility cannot substitute for validation.

The historical log records that v1 labels were sealed before that run's coefficient inspection. **The current analyst has since seen its contributions. This revision is not completely investigator-blind.** Text-only input masking cannot erase that exposure. The v2 sample, rules, annotations, self-review and coverage-based analysis plan were frozen before calculating v2 class summaries, with seal and analysis timestamps/hashes recorded. V120 reuse remains exploratory post-validation interpretation, not another confirmatory test.

## Where the revised domains came from

We selected one outcome by seeded SHA256 ordering within each of 58 existing cohort/source-category groups, then two native propositions per outcome: **116 propositions from 58 outcomes**. The packet contained original text, provenance and prior semantic judgments, with no utility values, coefficients, contribution signs or errors. Equal group coverage is a representation choice, not probability-proportional sampling; source categories were sampling strata, not annotation targets.

For each proposition, we recorded a local descriptive memo and grouped the observations into **20 domains**. For example, parameter compatibility and shared initialization motivated *computing operation*; definition/counting dependencies motivated *measurement definition*; animal fiber and tool prerequisites motivated *physical material use*; finite projects and continuing operation motivated *time/quantity*. Experience, illness, spending and social interaction also recurred. Individual memos, sample IDs and the sample-to-domain trace are published. No category was added because its utility contribution was large.

A further 24-proposition text-only check refined lexical scope before sealing, including distinctions between sports games and media artifacts, practices and skill practice, saving money and preventing harm, physical and public visibility, and talk about suffering versus actual suffering. These checks are **development**, not independent held-out validation. The analyst is not naive to prior themes, and some names overlap; this is a documented corpus-led revision, not a claim of induction free of prior concepts. Missing topics such as guilt/responsibility, some motivation terms and credit/lending remain visible rather than being forced into a moral category or optimized for coverage.

## Multidimensional coding and codebook

The [full codebook](SEMANTIC_TAXONOMY_V2_CODEBOOK.md) gives each domain a definition, inclusion/exclusion criteria, original source example and counterexample with feature IDs, operational rule and interpretive literature connection. A machine-readable version and all sentence mappings are retained. Multiple domains are allowed. The independent dimensions are:

- **Domain:** what a property concerns; not its causal direction or evaluation.
- **Event relation/direction:** ordered predicate candidates, local object text/valence, negation and scope flags. Causing and preventing suffering are separate signatures; nested/multiple frames remain ambiguous.
- **Actor and affected entity:** candidate roles copied from prior AI signatures with raw evidence and parse status. A separate **beneficiary** field remains unresolved because the existing data do not independently identify benefit. An affected party is not assumed to benefit.
- **Epistemic status:** entailed, characteristic, speculative or contradictory, plus unresolved for missing judgments. Modality is distinct from support. Existing support judgments are reused unchanged, not newly certified.
- **Evaluative polarity:** only an explicit, conventionally favorable/adverse local effect under its stated modality; never net utility, a preference claim or a sign read from coefficients. Discussion, narrative, negation and uncertain composition remain unresolved. Signature words such as “positive” are not evidence.

The domains are **inductive analytical groupings** with later theoretical connections, not categories borrowed wholesale from Schwartz, morality-as-cooperation or feature norms. The [literature rationale](SEMANTIC_TAXONOMY_V2_LITERATURE.md) explains each precedent and its limits; category-specific comparisons appear in the codebook.

## Coverage, consistency and validation limits

**1,763/2,827 propositions (62.4%) receive a domain; 1,064 remain uncodable and 345 are flagged ambiguous.** Coverage is lower than v1's 67.4%; this is disclosed, not treated as a failed quota to repair. All original propositions, including 449 speculative and one contradictory feature, remain in the frozen predictive inputs and the full attribution ledger. The original first-rater support counts are 554 entailed and 1,823 characteristic. Most polarity is unresolved: only 26 favorable and 15 adverse assignments in the full corpus. Candidate actor/affected slots parse for 2,799/2,259 propositions, respectively; parseability is not role accuracy. No validated beneficiary claims are made.

The same AI-assisted analyst read all 116 discovery propositions, the 24 check cases, all non-unresolved polarity candidates and all 20 domain example/counterexample pairs. Reverse-order deterministic annotation replay checks software consistency only. It is **not** inter-rater agreement. Existing independent Sol/Luna ratings cover 1,097 propositions in 71 outcomes: support agreement 58.5%, descriptive κ=.314; type agreement 56.6%. These provide limited evidence about prior epistemic coding, not about the new domains, direction, polarity or participants. Literal signature mismatch is not a semantic role disagreement rate.

There are **zero new independent domain raters and zero human validators**. New domain agreement and validity remain unestimated. A blank, result-masked packet for 122 outcomes outside the initial discovery sample, a separate matching key and scoring instructions are supplied for feasible independent review. Some additional text checks used non-discovery sentences, so this is not claimed to be untouched confirmatory data. No paid calls were essential to this exploratory amendment. Independent review must precede any claim that the revised taxonomy is validated or portable; publication-ready thematic reliability remains pending.

## Which properties contribute to our fitted predictions?

We reuse all **5,654 existing model/sentence contributions**. For each of four **separate** ledgers (domain, domain × event, epistemic status, local polarity), a multiply coded sentence's contribution is divided equally across its labels; the uncodable residual is retained. Each ledger plus the original reference intercept reconstructs all **360 outcome/model predictions**, maximum error **8.43e-14**. The four ledgers must not be added to one another. Labels are never new predictor inputs. No target values are read by this amendment's aggregation code.

The table reports **mean allocated native contribution conditional on an encoded class member in an outcome**, then averages outcomes. It depends on reference choice, elicitation frequency, native 1/n weights, label multiplicity and class definition; it is not an intrinsic property value. Intervals resample source-category blocks (1,999 draws), remain unresolved below three represented categories, and do not include coding error, graph utility uncertainty or multiplicity correction. All results are exploratory; source-category breadth does not prove topic independence. Zero member contribution means not encoded, not false property applicability.

| Domain | V120 outcomes / categories | PCA allocated mean [95% interval] | Mean-pooling mean | PCA positive / negative categories |
| --- | --- | --- | --- | --- |
| belief identity | 8 / 4 | 0.201 [0.009, 0.328] | 0.163 | 4 / 0 |
| bodily function safety | 26 / 14 | 0.052 [-0.025, 0.133] | 0.103 | 7 / 7 |
| computing operation | 27 / 14 | -0.001 [-0.031, 0.029] | 0.009 | 7 / 7 |
| control security | 32 / 16 | 0.009 [-0.032, 0.047] | 0.026 | 9 / 7 |
| ecological process | 20 / 11 | 0.189 [0.054, 0.340] | 0.138 | 10 / 1 |
| felt experience | 25 / 16 | -0.035 [-0.107, 0.015] | 0.001 | 6 / 10 |
| finance exchange | 39 / 16 | -0.100 [-0.274, 0.060] | -0.067 | 9 / 7 |
| institutional process | 32 / 15 | 0.051 [0.006, 0.088] | 0.040 | 8 / 7 |
| knowledge communication | 48 / 20 | 0.082 [0.038, 0.130] | 0.114 | 16 / 4 |
| legal permission status | 27 / 15 | 0.019 [-0.031, 0.055] | 0.014 | 8 / 7 |
| measurement definition | 17 / 13 | 0.004 [-0.020, 0.024] | 0.049 | 6 / 7 |
| media artifact | 24 / 12 | -0.038 [-0.105, 0.037] | -0.027 | 8 / 4 |
| physical material use | 38 / 19 | 0.025 [-0.014, 0.064] | -0.010 | 14 / 5 |
| physical movement | 11 / 9 | 0.008 [-0.180, 0.109] | 0.070 | 6 / 3 |
| public visibility | 22 / 11 | -0.027 [-0.061, 0.012] | -0.112 | 5 / 6 |
| skill task performance | 34 / 19 | -0.017 [-0.043, 0.005] | -0.032 | 9 / 10 |
| social interaction | 64 / 27 | 0.057 [0.017, 0.102] | 0.007 | 20 / 7 |
| time quantity | 44 / 24 | 0.004 [-0.016, 0.024] | -0.025 | 14 / 10 |
| uncertainty content | 33 / 20 | -0.052 [-0.086, -0.017] | -0.042 | 4 / 16 |
| work prerequisites | 33 / 18 | 0.004 [-0.016, 0.021] | -0.008 | 11 / 7 |
| uncodable | 117 / 28 | -0.022 [-0.088, 0.036] | -0.050 | 16 / 12 |

Knowledge/communication, social interaction and ecological properties have positive conditional B0 means on average, while explicit uncertainty tends negative across more categories. Each has exceptions. Finance/exchange spans opposite effects and its interval crosses zero; it should not be read as a universal adverse feature. Belief/identity has a positive association despite lacking an intrinsically favorable direction, illustrating a topical interpretation that the taxonomy must retain.

Conventional local polarity is sparse. The adverse stratum has a negative B0 mean in seven encoded V120 outcomes across four categories, with one category pointing the other way. The favorable stratum's interval spans zero. Neither supports a universal evaluative mechanism, and these observations do not validate the polarity rules.

| Local effect polarity | V120 propositions | Outcomes / categories | PCA allocated mean [95% interval] | Mean-pooling mean | PCA positive / negative categories |
| --- | --- | --- | --- | --- | --- |
| adverse | 9 | 7 / 4 | -0.157 [-0.256, -0.035] | -0.170 | 1 / 3 |
| favorable | 17 | 11 / 9 | 0.044 [-0.003, 0.077] | 0.132 | 8 / 1 |
| unresolved | 1857 | 120 / 28 | 0.063 [-0.128, 0.249] | 0.009 | 17 / 11 |

Keeping event direction makes a material difference to interpretation. The following conceptually relevant strata are shown descriptively, not selected for significance; the complete table contains every observed stratum and explicit zero-member cohort cells.

| Domain × event signature | V120 outcomes / categories | PCA allocated mean [95% interval] | Mean-pooling mean | PCA positive / negative categories |
| --- | --- | --- | --- | --- |
| knowledge communication  /  enables:unresolved:affirmed | 11 / 9 | 0.162 [0.079, 0.259] | 0.205 | 9 / 0 |
| social interaction  /  enables:unresolved:affirmed | 7 / 5 | 0.036 [0.017, 0.053] | 0.026 | 5 / 0 |
| finance exchange  /  changes unspecified:unresolved:affirmed | 11 / 5 | -0.088 [-0.140, -0.008] | -0.079 | 1 / 4 |
| finance exchange  /  decreases:unresolved:affirmed | 14 / 7 | -0.070 [-0.147, 0.055] | -0.017 | 4 / 3 |
| bodily function safety  /  causes:adverse:affirmed | 0 / 0 | unresolved [unresolved, unresolved] | unresolved | 0 / 0 |
| bodily function safety  /  prevents:adverse:affirmed | 3 / 3 | 0.027 [-0.026, 0.078] | 0.071 | 2 / 1 |

Information-enabling statements have a positive B0 mean across nine represented source categories; this is a hypothesis about encoded statements, not evidence of a universal information value. Harm-causation and harm-prevention remain different, often sparse cells rather than being pooled into bodily welfare. Many combinations cannot support a stable cross-topic interpretation. Full category signs, co-occurring domain counts, all within-category contrasts for the coverage-selected figure classes and contrary sentence examples are published. Source-category diversity and domain co-occurrence are descriptive diagnostics, not control for all semantic confounds.

The complete class table also reports entailed/characteristic-only and unambiguous-member subtotals, with their actual denominators. These retain original sentence weights, do not renormalize inputs and do not change predictions. They help expose dependence on uncertain annotations; they are not newly fitted sensitivity models. Cross-topic contradictions and negative results are retained rather than relabeled.

Concrete prior sentence effects are unchanged: “can cause substantial financial losses” contributes about −.238 to B0, whereas “supports animal welfare” contributes about +.179. Yet “can occur during ordinary play or interaction” contributes about −.191. That innocuous counterexample and positive belief-affiliation associations constrain any straightforward evaluative reading. The [preserved v1 subsection](SEMANTIC_PROPERTIES_CONTRIBUTING_TO_UTILITY_PREDICTIONS.md) retains exact decomposition equations, reference/scaling diagnostics, native tails and PCA/mean comparison; its taxonomy section is historical and superseded by this amendment.

![Figure E2: revised coverage-selected classes](../../artifacts/utility_taxonomy_amendment_v2/figures/Figure_E2_taxonomy_amendment.png)

Figure E2 uses ten domain/event strata selected solely by corpus coverage before revised summaries. Panel A shows both frozen models with category-block intervals; panel B shows B0 in all 28 V120 source categories. Gray means no encoded member. Figure E is preserved unchanged as the v1 figure. SVG, PDF, PNG and the class key are supplied for E2.

## Interpretation and handoff

The resulting domains are meaningful as documented recurring descriptions of the generated text. Feature-norm precedents justify retaining properties and original variants; frame/event research motivates preserving relational direction and participants; value/morality theories suggest comparisons only where the proposition supports them. None establishes new annotation accuracy. The stronger provenance and codebook improve auditability, but independent thematic validation remains pending.

The preservation check also detected one changed macOS Finder `.DS_Store` metadata file inherited from the earlier preservation manifest. Its expected and observed hashes are recorded as a pinned, non-scientific exception; the original manifest was not edited and no scientific artifact is excepted. Original scratchpad/handoff bytes were snapshotted before adding the requested amendment. Every frozen model, prediction, annotation, figure and prior result remains unchanged.

These are associations with **our fitted regressions**, not evidence that GPT-4o internally uses these categories, and no semantic intervention here identifies a causal preference. Existing negative comparisons, the original hold recommendation and all V120 metrics remain unchanged. No predictive model is retrained or selected and no actual task-preference experiment is started. Further annotation changes must use a new version, disclose exposure, retain this mapping, and freeze before new summaries.

## Literature


The categories in this amendment are local analytical descriptions of generated propositions. They are not an established human-value scale, a set of human semantic norms, or evidence of the language model's internal ontology. The sources below support methodological choices and carefully delimited interpretations; they do not validate our labels.

## Feature production and normalization

McRae, Cree, Seidenberg and McNorgan (2005) report empirically collected semantic feature production norms for 541 living/nonliving basic-level concepts. This supplies a precedent for starting with produced properties and examining their distribution rather than declaring a value taxonomy in advance. Our unit differs: AI-generated propositions about outcomes, including institutions and events, rather than human-generated properties of concrete concepts. We retain specific properties as well as broad ones and do not require a property to occur across many outcomes to count as meaningful. [Semantic feature production norms for a large set of living and nonliving things](https://link.springer.com/article/10.3758/BF03192726), *Behavior Research Methods*, 37, 547–559. DOI: 10.3758/BF03192726.

Devereux, Tyler, Geertzen and Randall (2014; online 2013) preserve linguistic variants underlying normalized feature labels and provide production-frequency information in the CSLB norms. That motivates our original sentence IDs, raw wording, open-code notes and explicit many-to-many mapping. Broad domain aggregation is a lossy organizational layer, not a claim that its sentences are equivalent predicates. Here occurrence counts are AI elicitation counts, not human production frequencies, and normalization is an AI-assisted lexical operation with incomplete coverage. [The Centre for Speech, Language and the Brain (CSLB) concept property norms](https://pmc.ncbi.nlm.nih.gov/articles/PMC4237904/), *Behavior Research Methods*, 46, 1119–1127. DOI: 10.3758/s13428-013-0420-4.

## Event structure, predicates and participants

Baker, Fillmore and Lowe's (1998) FrameNet project links corpus evidence, predicates and frame-specific participant roles. It motivates separating the domain of a statement from its relation, object and participants. We do not implement FrameNet annotation: lexical frame candidates and copied prior AI participant judgments remain uncertain. A participant affected by a harmful event is not thereby its beneficiary. [The Berkeley FrameNet Project](https://aclanthology.org/P98-1013/), ACL, 86–90. DOI: 10.3115/980845.980860.

Zacks and Tversky (2001) discuss event categories, part structure, goal relations, causal organization and temporal structure. This supports keeping timing, quantity, prerequisites, causal direction and participant relations visible rather than compressing each event into a topic label. It does not establish the validity of our automatic extraction or our local domain inventory. [Event structure in perception and conception](https://pubmed.ncbi.nlm.nih.gov/11271755/), *Psychological Bulletin*, 127, 3–21. DOI: 10.1037/0033-2909.127.1.3.

## Values and morality as interpretation, not imposed codes

Schwartz (2012) describes ten basic personal values and their motivational relationships. Some bodily-security, experiential, legal-control or social properties can be compared with security, hedonism, self-direction or benevolence. These are tentative connections: a legal permission is a world property, not proof of self-direction motivation; a computational operation needs no value counterpart. We neither translate every domain into a Schwartz value nor infer values from utility signs. [An Overview of the Schwartz Theory of Basic Values](https://doi.org/10.9707/2307-0919.1116), *Online Readings in Psychology and Culture*, 2(1). DOI: 10.9707/2307-0919.1116.

Curry, Mullins and Whitehouse (2019) examine cooperation-based moral themes across ethnographic accounts from 60 societies, including kin/group helping, reciprocity, bravery, deference, division and possession. This offers comparisons for explicitly cooperative, ownership or authority propositions. A generic relationship is not necessarily cooperation, and taxation is not automatically fairness. We do not import those moral themes as our domain labels or use their expected moral valence to assign regression contributions. [Is It Good to Cooperate? Testing the Theory of Morality-as-Cooperation in 60 Societies](https://www.journals.uchicago.edu/doi/10.1086/701478), *Current Anthropology*, 60, 47–69. DOI: 10.1086/701478.

## What these connections justify

The precedents motivate corpus-first feature identification, retention of original variants, multidimensional event coding and explicit separation of semantic content from evaluation. They do not establish a universal taxonomy, validate the current AI annotations, imply cross-cultural transfer, or identify GPT-4o's internal mechanisms. Category-specific analogies and exclusions appear in the codebook. All links above were checked against primary publication/author sources on 2026-11-11; this is a focused methodological review, not a systematic literature search.
