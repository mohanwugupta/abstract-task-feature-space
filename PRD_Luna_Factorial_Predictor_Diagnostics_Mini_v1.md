# Mini PRD: Why do frozen preference predictors fail on simple outcome changes?

**Status:** Offline diagnostic analysis only (exploratory).  
**Study:** Luna outcome-preference generalization; no new model training or Luna/API calls.  
**Implementation repo:** https://github.com/mohanwugupta/abstract-task-feature-space  
**Related interpretation:** https://github.com/mohanwugupta/task-preference-composition

## Research question

The independent ModernBERT scorer and pairwise cross-encoder predicted near 50/50 on new factorial outcomes, including comparisons where Luna overwhelmingly selected an improved outcome. Determine whether the failures reflect **incorrect direction**, **too-small predicted changes**, or **systematic variation by consequence family/construction**. Contrast this descriptively with the separate composition study, where independently measured constituent values predicted new combinations. Do not assume the two studies use commensurate prediction tasks.

## Fixed sources and guardrails

- Use the completed **PR #2**, branch `codex/luna-pairwise-cross-encoder-code-v1`, and its frozen prediction/evaluation artifacts. Prefer `artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/run/predictions/FORECASTS.json`, `run/evaluation/pair_results.csv`, the prepared factorial pairs, outcome roster, and response counts. Resolve exact version/paths and verify stored manifests and seals before analysis.
- Include **independent**, **cross**, and, wherever correctly available on the same comparisons, frozen **R0/R1/R2**. Use the predeclared **three-seed probability averages** for ModernBERT; preserve individual-seed results as a sensitivity. Do not retrain, retune, or choose a seed based on factorial results.
- Factorial inventory: **50 families, 400 unique outcomes, 600 pairs**: 400 single-axis, 100 concordant, 100 tradeoff; both independent/integrated constructions. Keep all **11,988 valid of 12,000 scheduled** responses and original tie/missingness rules. Never turn unavailable choices into negative responses.
- Only the **500 single-axis/concordant pairs** have a predefined favorable direction. Tradeoffs have **no prescribed correct winner**; analyze them separately.
- Treat results as **post hoc descriptive diagnostics** of an already exposed factorial bank. No confirmatory, causal, or internal-representation claims.

## Analysis 1 — Does the predictor move in the right direction?

For each of the 500 directional pairs, use the locked `intended_favorable_cell` and exact pair IDs to identify the better outcome. Reconstruct an **order-balanced probability of choosing the favorable outcome** from the frozen canonical option probabilities in both display orientations. Verify sign/orientation against source implementation and a few raw-pair examples; do not infer the favorable outcome from Luna's response. For the cross-encoder, ensure the reverse-pair handling already embedded in the saved model is not applied twice.

Report, separately for single-axis and concordant pairs:

- Fraction with `p(favorable) > 0.5`, `< 0.5`, or exactly `0.5` (give a tie convention).
- Observed fraction choosing the favorable option and the gap between prediction and observed frequency.
- Distribution of the **signed prediction margin** `p(favorable) - 0.5` (median, quartiles, histogram); optional log-odds margin when finite.
- Valid-judgment-weighted log loss and Brier score using actual physical-order predictions, reproducing previously published totals before producing new diagnostics.

**Critical control:** in this frozen bank the favorable outcome is the later cell in all directional comparisons. An `always choose the later cell` heuristic therefore achieves perfect *directional* majority accuracy on these items. Explicitly report that oracle/ordering benchmark and **never interpret favorable-direction accuracy alone as proof of semantic understanding**. Balance display order to remove response-position bias; do not confuse this with re-randomizing the stimulus cell ordering.

## Analysis 2 — Does the model respond strongly enough?

Classify directional outcomes into three diagnostic bins: **wrong sign**, **correct sign but weak** (use a *descriptive* threshold, e.g., `0.50 < p(favorable) <= 0.55`, declared before running this analysis), and **correct sign with appreciable margin** (`> 0.55`). Report continuous margins as the main analysis; the bins are only interpretive aids. Compare each model's predicted probability against Luna's *empirical* choice fraction per pair, not just majority labels.

Plot a scatter/density of observed versus predicted favorable-choice rates, with a 0.5 reference line; show the empirical rate distribution and highlight where near-chance forecasts persist despite nearly unanimous choices. Analyze 100 tradeoffs separately using observed canonical choice frequency and absolute margin `|p(A)-0.5|`; no directional accuracy claim for those.

## Analysis 3 — Where do failures cluster?

Produce tables/plots by **domain**, **family**, **independent vs integrated construction**, and **single-axis vs concordant** contrast. Include the paired independent-versus-integrated version of matched family/contrast IDs where present. Report per-family mean signed margin, log loss, and observed favorable-choice rate. Use existing 50-family/domain-stratified bootstrap indices for uncertainty where the statistic is supported; otherwise resample complete families, with the seed/method and dependence limitations recorded. Avoid treating 500 pairs or 11,988 replies as independent families.

For the most diagnostic examples (e.g., 5 wrong-sign and 5 near-zero predictions, if available), print **both verbatim outcomes, their changed wording/quantity, Luna's choice frequency, and each model's probability**. Select examples by a mechanical rule, not narrative convenience. Do not issue new LLM judgments or generate new semantic labels.

**Optional if already joinable without new inference:** link the previous fact-recoverability measurements using exact outcome IDs/text hashes, and report whether factual accessibility correlates with these directional margins. If the relevant probes cannot be joined cleanly, document the limitation rather than guessing.

## Cross-study synthesis — No pooled performance comparison

Add one concise paragraph or comparison table using the **published** `task-preference-composition` Study 1 handoff. Explicitly state that its best calibrated outcome-transfer model used **measured values for known constituents** (72 standalone outcomes and B-stage singleton/baseline anchors) and predicted their combinations (0.528 log loss / 81.4% response accuracy); the present ModernBERT task predicts preferences involving **unmeasured new outcomes**. The designs, stimuli, supervision, and benchmarks differ. Do **not** combine the accuracy/log-loss values into a common effect size, or claim that constituent measurement has causally solved the ModernBERT failure. Mark the “known constituent values vs. new constituents” comparison as a **future controlled experiment**, not part of this PRD.

## Deliverables / acceptance criteria

Write into a **new versioned diagnostic directory**, leaving frozen data and prior reports untouched:

1. `PAIR_DIAGNOSTICS.csv`: all 600 pairs with exact identity, construction, domain/family, prescribed favorable direction or NA, valid counts, observed probability, each model's order-balanced probability, signed/absolute margins, and diagnostic status.
2. `SUMMARY.md`: short explanation of direction, magnitude, heterogeneity, cross-study relevance, and what remains unknown; include exact sample sizes and uncertainty.
3. At most **three publication-quality figures**: favorable-choice calibration; model margin distributions by contrast; family/domain or matched construction differences.
4. `REPRODUCE.md` plus runnable offline analysis script, input hashes/commit refs, and tests for orientation, source-seal integrity, all-600 coverage, no training, no API calls, and reproduction of the original published log-loss totals to numerical tolerance.

**Definition of done:** all existing metrics reconstituted; clear answer to whether the frozen predictors have wrong signs, inadequate magnitudes, or both; descriptive breakdown by construction/family; cautious cross-study comparison; no model search, RunPod Pod, new preferences, or unnecessary additional predictor experiments. Stop and send the researcher a compact handoff.
