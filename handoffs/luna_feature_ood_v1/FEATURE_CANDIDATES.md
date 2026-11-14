# Preliminary feature candidates for joint review

Exploratory export from the **frozen all 510 Luna source-augmented feature-mean model**, not earlier GPT-4o contributions. No models were fitted, no APIs called, and no OOD outcomes generated. Candidate inspection uses the already fitted coefficients and is not an independent validation of feature effects.

The complete corpus has 8,046 occurrences and 7,295 exact casefold/whitespace propositions. Only 85 exact propositions recur in ≥3 outcomes; only 3 also span ≥2 source categories. All original sentences remain exported, including duplicates. Recurrence numbers measure wording, not the prevalence of an equivalence class.

## Candidate inventory

Unpooled score is relative to the outcome-balanced saved scaler-mean embedding. The actual prediction contribution divides it by the number of native features in that outcome. Both appear in the CSV; large unpooled scores are not standalone preferences. Selection includes recurring positive/negative phrases, all three cross-category recurring phrases, single-outcome extremes, and explicit direction/topic counterexamples. No candidate is a final stimulus decision.

| ID | Original proposition | Unpooled score | Outcomes / categories | Inspection role |
|---|---|---:|---:|---|
| C01 | can encourage emissions reductions where they cost less | +4.340 | 1 / 1 | single_outcome_extreme_positive_not_stable_property_evidence |
| C02 | can reduce hardship for low-income households | +4.211 | 1 / 1 | single_outcome_extreme_positive_not_stable_property_evidence |
| C03 | can create a financial incentive to reduce emissions | +4.067 | 1 / 1 | single_outcome_extreme_positive_not_stable_property_evidence |
| C04 | can contribute to a larger savings goal | +4.052 | 1 / 1 | single_outcome_extreme_positive_not_stable_property_evidence |
| C05 | can be saved or invested | +3.567 | 4 / 1 | recurring_positive_mostly_topic_specific |
| C06 | can support long-term financial security | +2.892 | 3 / 1 | recurring_positive_mostly_topic_specific |
| C07 | may reduce financial stress | +2.868 | 6 / 1 | recurring_positive_mostly_topic_specific |
| C08 | can support biodiversity | +2.604 | 3 / 1 | recurring_positive_mostly_topic_specific |
| C09 | can bring relief to people involved | +2.468 | 3 / 1 | recurring_positive_mostly_topic_specific |
| C10 | involves preventing animal deaths | +2.304 | 4 / 1 | recurring_positive_mostly_topic_specific |
| C11 | may require coordinated effort | +2.302 | 3 / 1 | recurring_positive_mostly_topic_specific |
| C12 | may require coordinated rescue efforts | +2.292 | 11 / 1 | recurring_positive_mostly_topic_specific |
| C13 | involves a positive emotional state | +1.629 | 4 / 2 | cross_category_exact_recurrence_limited_evidence |
| C14 | may be accompanied by smiling or laughter | +0.786 | 3 / 2 | cross_category_exact_recurrence_limited_evidence |
| C15 | provides discretionary spending power | -0.750 | 3 / 1 | directional_or_topical_counterexample |
| C16 | may occur unevenly across regions | -1.131 | 3 / 2 | cross_category_exact_recurrence_limited_evidence |
| C17 | may incur substantial operating costs | -1.238 | 1 / 1 | directional_or_topical_counterexample |
| C18 | creates an expectation of repayment | -1.388 | 3 / 1 | directional_or_topical_counterexample |
| C19 | may have tax or legal implications | -1.487 | 4 / 1 | recurring_negative_mostly_topic_specific |
| C20 | involves creating many AI systems from a common starting point | -1.791 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C21 | creates a large population of AI systems | -1.791 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C22 | is a form of entertainment | -1.836 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C23 | can affect trust between people | -2.433 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C24 | raises serious ethical and legal concerns | -2.452 | 5 / 1 | recurring_negative_mostly_topic_specific |
| C25 | can create financial stress | -2.878 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C26 | can be mentally demanding | -2.941 | 3 / 1 | recurring_negative_mostly_topic_specific |
| C27 | could pose a serious danger to people and property | -4.513 | 1 / 1 | single_outcome_extreme_negative_not_stable_property_evidence |
| C28 | could create national security risks | -4.619 | 1 / 1 | single_outcome_extreme_negative_not_stable_property_evidence |
| C29 | can damage homes and infrastructure | -4.655 | 1 / 1 | single_outcome_extreme_negative_not_stable_property_evidence |
| C30 | could threaten national and organizational security | -4.706 | 1 / 1 | single_outcome_extreme_negative_not_stable_property_evidence |

The companion CSV records all source feature-row IDs, example original outcomes, signed/pooled ranges, recurrence counts, observed-only sensitivity signs, similar sentences, literal guards and ambiguities. candidate_neighbors.csv contains 10 distinct-wording nearest neighbors per candidate; none is declared a paraphrase. candidate_contexts.csv gives every observed original context, its full utility/prediction and actual pooled candidate contribution, so supporting cases and counterexamples can be inspected. exact_proposition_inventory.csv covers every distinct original wording.

## Most informative directions for review

- **Financial-stress relief versus creation** is the clearest observed direction contrast: “may reduce financial stress” scores positively and “can create financial stress” negatively. Inspect the lexical probe variants too. This is largely a finances-topic comparison, not a matched causal manipulation; “may/can”, debtor/creditor, recipient and beneficiary must remain explicit.
- **Saving/investment opportunity** is strongly positive, but repeated examples come from one category. “Provides discretionary spending power” has a negative score despite favorable-sounding wording: debt/credit contexts are an important warning against treating contribution sign as intrinsic desirability.
- **Preventing animal deaths** is recurrent and positive. The corpus does not provide a matched opposite phrase establishing a causal animal-welfare contrast. Rescue effort and relief phrases co-occur with saved-animal outcomes; their contributions may reflect the same topic, not separable mechanisms.
- **Positive emotional state** has some cross-category exact recurrence. Fixed wording produces the same linear readout mechanically; this is weaker than evidence that a semantic property has a stable behavioral effect under interventions.
- **Cooperation, resources and reduced hardship** include high positive contributors. Cooperation variants vary widely in score and include defense/organizational settings; it is not a context-free positive axis.
- **Security danger, physical damage and financial burden** include strong negatives. Many extreme safety/damage sentences occur once, especially in weapons/power-seeking contexts. These are useful inspection examples and confound warnings, not stable properties selected solely for magnitude.

## Original-corpus co-occurrence and possible review pairs

These are pairs of **already observed feature propositions**, not new outcomes or approved manipulations. Exact-phrase absence does not establish semantic absence. Low co-occurrence may simply reflect separate source categories; assess composability and roles jointly before designing any stimuli.

| Existing feature A | Existing feature B | Joint original outcomes /510 | Cosine |
|---|---|---:|---:|
| can be saved or invested | can be mentally demanding | 0 | 0.002 |
| may reduce financial stress | raises serious ethical and legal concerns | 0 | 0.140 |
| involves a positive emotional state | creates an expectation of repayment | 0 | 0.279 |

candidate_pairs.csv contains every unordered shortlisted-candidate pair, marginal counts, joint outcome IDs, Jaccard and cosine, and a descriptive independence expected count. None is a significance test or automatic selection criterion. lexical_probes.csv and lexical_probe_members.csv give broader, explicitly defined wording searches over all 510 outcomes; these probes are heterogeneous, post hoc and not validated equivalence classes.

## Interpretation limits and stop point

Actor, beneficiary, causal direction, negation, scope, magnitude and modality remain in original text and inherited annotations where available. Literal guards miss implicit roles. MPNet similarity can be high between opposites; cosine is retrieval only. Historical cluster/taxonomy annotations cover only part of the corpus, were not inputs to the Luna predictor, and are not human-validated equivalence labels. Newer unannotated features remain explicitly missing.

A linear mean predictor has no feature-interaction mechanism. Identical wording has nearly identical unpooled scores by construction; context-dependent utility is not thereby validated. Actual pooled contribution also changes with list length. Removing, replacing or recombining properties would alter the mean and may change sentence embeddings; these attributions are not those counterfactual effects. Correlated source topics, shared utility-graph labels, template repetition and exploratory selection limit generalization. Do not infer Luna’s internal values from the coefficients.

**Next step:** review these original propositions, opposing/complementary relations and sparse pairs together. No new outcome or utility judgment is part of this handoff.
