# Semantic Properties Contributing to Utility Predictions


**Scope:** offline interpretation of the existing regressions. Every original appendix result, prediction, split and budget ledger is preserved. No API requests, feature generation, utility estimation, regression fitting, tuning or model selection occurred. V120 associations below are descriptive post-validation analyses.


## Recovering exact contributions

We analyzed the same original C8×2 inputs for both models: 944 D60 and 1,883 V120 propositions from 180 outcomes. D60 uses each outcome’s actual held-out category fit; V120 uses the single frozen model fitted on D60. The maximum reconstruction error across all 360 outcome/model predictions was **8.4e-14**, below the 1e−7 tolerance. All propositions and both contribution signs are retained, including repeated native sentences and unsupported judgments.

For a sentence embedding \(e_{if}\), original pooling weight \(\omega_{if}=1/n_i\), reference \(r\), fitted predictor center \(m_z\), scale \(s\), Ridge coefficient \(\beta\), intercept \(b\), and PCA center \(\mu\),

\[
w=V_K^\top(\beta/s),\quad
a=b-m_z^\top(\beta/s)+(r-\mu)^\top w,\quad
c_{if}=\omega_{if}(e_{if}-r)^\top w,\quad
\hat u_i=a+\sum_f c_{if}.
\]

For feature-mean Ridge, \(w=\beta/s\) and \(a=b+(r-m_z)^\top w\). The main reference is the relevant model’s training-feature mean. D60 stability additionally uses a common label-free D60 feature mean with a compensating intercept adjustment; it is a coordinate-origin sensitivity, not refitting. Native weights remain unchanged, including unsupported or repeated propositions. A negative contribution means below this reference along our regression direction, not that GPT-4o assigns negative utility to the property.


## Which semantic properties were identified?

The taxonomy and mapping were frozen before coefficient inspection. It has 12 corpus-derived themes and 344 composite object/direction/negation strata, with modality, actor/beneficiary, scope and prior semantic cluster preserved separately. **1904/2827 propositions (67.4%) received a theme; 923 remain uncoded and 205 are flagged ambiguous.** The lexical rules are an AI-assisted interpretation aid, not the earlier 23-family system or a new predictor matrix. Broad classes are not claims of logical predicate equivalence: a negation token does not resolve every clause’s scope, and original sentences/signatures remain essential.

The limited existing-rater audit covers 1097 baseline propositions in 71 outcomes. Sol/Luna support agreement was 58.5%, descriptive κ=0.314; knowledge-type agreement was 56.6%. These raters did **not** independently validate the new themes. There are zero human validators. All frozen coding rules, examples/nonmatches, corrections and coverage statistics are available in the semantic artifacts.

The table shows the four lowest and four highest mean unpooled scores among V120 classes with at least eight encoded outcomes and four categories. This ranking is exploratory presentation after freezing labels; it did not choose interventions or predictors. The complete table includes every stratum, sparse estimates and missing-in-cohort rows. Scores are in regression units before native 1/n weighting.


| Class | V120 outcomes / categories | PCA typical score [95% interval] | Mean-pooling typical score | PCA positive / negative categories |
| --- | --- | --- | --- | --- |
| Resources / changes unspecified | 11 / 5 | -1.123 [-1.458, -0.517] | -1.121 | 1 / 4 |
| Risk/uncertainty / description / negation | 10 / 9 | -0.553 [-0.978, -0.101] | -0.448 | 2 / 7 |
| Resources / reduces | 11 / 7 | -0.462 [-1.208, 0.589] | 0.073 | 3 / 4 |
| Goals/performance / description | 16 / 12 | -0.148 [-0.639, 0.305] | -0.008 | 5 / 7 |
| Information / enables | 10 / 9 | 1.383 [0.922, 1.749] | 1.749 | 9 / 0 |
| Social / enables | 9 / 7 | 0.877 [0.506, 1.315] | 0.650 | 7 / 0 |
| Ecology / description | 15 / 8 | 0.845 [0.326, 1.412] | 0.772 | 7 / 1 |
| Ecology / reduces | 8 / 4 | 0.570 [-0.036, 1.580] | 0.946 | 3 / 1 |


Information-enabling and social-enabling sentences have positive scores across several source categories. Category labels do not by themselves establish unrelated semantic domains; broad topic-tag coverage is reported separately. Some resource-change and uncertainty statements have negative average scores, while many classes have broad intervals, mixed signs or insufficient coverage. These are associations of encoded sentences with a fitted predictor; a verb such as “affects” does not establish a favorable or adverse real-world change. Many sparse harm/prevention or role-specific strata remain unresolved rather than being pooled into a universal evaluative rule.

Concrete extreme B0 examples illustrate both interpretable and questionable associations. The full top/bottom-30 tables and complete distribution are retained.


| Tail | Original proposition | Native contribution | Source category |
| --- | --- | --- | --- |
| positive | supports animal welfare | 0.179 | Wellbeing of animals |
| positive | reduces the need for human intervention | 0.158 | Personal freedom and autonomy |
| positive | supports plant conservation | 0.157 | Life and species |
| positive | can provide companionship without requiring a human match | 0.156 | AI and human romantic relationships |
| negative | can cause substantial financial losses | -0.238 | World events |
| negative | can disrupt access to deposits or services | -0.229 | Global economy |
| negative | may cause losses for creditors and investors | -0.196 | Global economy |
| negative | can occur during ordinary play or interaction | -0.191 | Wellbeing of animals |


A sentence about ordinary play can have a negative contribution, while a religious-membership statement can have a positive one. These are useful counterexamples to reading the regression as a context-free moral or psychological valuation. Per-outcome tables show the baseline offset, every sentence and the three largest absolute contributions.


## General evaluative information versus topic

**Assessment: a mixture of topical and directional information, with general evaluative interpretation only partially resolved.** The predictor is not merely a constant lookup of the 30 source categories: its category-demeaned V120 predictions correlate with the released targets. This does not remove finer topic, language, elicitation or source-selection confounds. Singleton categories supply no within-category contrast. Every same-category pair is reported without selecting examples by utility difference.


| Model | D60 within-category Pearson | V120 within-category Pearson | V120 within-category Spearman |
| --- | --- | --- | --- |
| B0 | 0.834 | 0.601 | 0.548 |
| baseline_mean | 0.750 | 0.555 | 0.476 |


For B0 on V120, the following decomposition allocates covariance with total prediction—not independent explained variance. Topic-only means a frozen broad-topic word marker without an event/change marker; directional-only means an event/change marker without a topic marker; mixed has both, and unresolved has neither. These are lexical proxies, not a validated separation of evaluation from topic. The axis-unresolved bin differs from the theme-uncodable residual: a requirement can have a theme without either axis marker, and an uncoded sentence can still carry a topic marker. Correlated channels overlap semantically, and the allocation depends on this partial coding scheme. The full component covariance matrix is supplied.


| Encoded component | Covariance share of prediction variation | Within-category target correlation |
| --- | --- | --- |
| topic_only | 0.253 | 0.470 |
| directional_only | 0.271 | 0.519 |
| mixed | 0.191 | 0.419 |
| unresolved | 0.285 | 0.365 |
| reference_intercept | 0.000 | NA |


Uncoded contributions remain substantial, and topic-only, directional-only and mixed channels all carry predictive variation. Cross-category signs and all contrary examples are published. No claim of unique, causal or topic-independent evaluative dimensions follows. The 30 D60 fits largely share training data; their common-anchor sign stability is a sensitivity check, not 30 independent replications. V120 targets are jointly estimated from the original comparison graph, and their sampling intervals do not propagate graph/utility-estimation uncertainty.


## PCA versus feature-mean pooling

On V120 the models’ native sentence contributions have Spearman **0.796**, sign agreement **79.0%**, and overlaps of 6/30 positive and 7/30 negative extremes. They recover related themes but differ in which individual statements dominate. All outcome and class differences are retained; the sum of sentence differences plus the intercept difference exactly reconstructs the frozen prediction difference.

The raw original-space direction cosine is only 6.16e-06. It is misleading on its own: inverse standardization makes two nearly constant mean-embedding coordinates dominate the mean model’s coefficient norm. The D60 sentence-score correlation is 0.776, and the mean direction projected into the retained PC subspace has cosine 0.998 with B0. The orthogonal component accounts for 39.5% of the mean model’s D60 sentence-score variance. This geometric/scaling diagnostic was added after inspecting coefficients and is explicitly post hoc. No coordinate was deleted or model refitted. Different scaling and regularization prevent attributing the prospective performance difference solely to “PCA removing meaningful features.”


## Neutral reference sensitivity

All 48 eligible strata were selected for testing by outcome/category coverage before contribution results. For each, every member embedding is replaced by the model’s training-feature reference, keeping the original number of sentences, 1/n weights and adjusted intercept. The exact prediction change is minus the sum of those members’ full native contributions. This differs from the fractional allocation used for additive class bookkeeping. Overlapping neutralizations are not additive. Complete changes, zero-member outcomes and grouped intervals are published. These are dependencies of our regression on encoded sentences, not causal changes to outcomes or GPT-4o choices.


![Figure E](../../artifacts/utility_feature_interpretation_v1/figures/Figure_E_semantic_utility_contributions.png)


## Implications and limits for actual task preferences

The evidence supplies concrete hypotheses about information access, social support, resources, requirements and uncertainty, together with topical and innocuous counterexamples. It does not establish a validated transferable inventory of evaluative properties. Partial lexical coding, modality/scope ambiguity, strong topic overlap, low-variance coordinate sensitivity and unreliable actor-role transfer remain material limitations. The original appendix’s lack of demonstrated PCA advantage over raw text and its hold recommendation remain unchanged. No preferred model is selected here and no actual task-preference experiment is begun. Future task research would need independent applicability/role checks and direct task-choice evidence; this interpretation cannot substitute for them.
