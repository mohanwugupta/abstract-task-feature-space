# Frozen factorial predictor diagnostics (exploratory)

Verified 50 families, 10 locked domains, 400 exact outcomes and 600 pairs: 400 single-axis,100 concordant,100 tradeoff; both constructions. All11,988 valid responses of12,000 planned remain;12 missing/invalid slots are not negative choices. The primary ModernBERT forecasts are the frozen three-seed probability averages. R0/R1/R2 are their actual orientation-conditioned frozen forecasts on the same pairs. No weights were read, inference run, parameters fit, or API calls made.

**Both wrong directions and weak responses are present.** The independent scorer has 227/500 wrong signs; the cross-encoder has 268/500. Of correct-sign forecasts, 269/273 independent and 232/232 cross forecasts remain at or below0.55. Mean favorable probabilities are 50.1214% and 49.9835%, versus Luna's empirical equal-order mean 99.4300%. This is not a sensitivity-only failure: many signs are also wrong. R0/R1/R2 have correct-direction rates 51.0%, 45.4%, and 39.6%; wider R1/R2 margins do not establish better directions.

## Direction and magnitude

Order-balanced p(favorable) averages the two probabilities of canonical i, then complements only if the locked favorable cell is canonical j. The cross-encoder reverse-pair operation is already embedded in the stored forecast and is not applied again. Observed balanced rates average valid response fractions in each orientation; separate count-weighted frequencies preserve unequal valid counts. Physical-order loss/Brier use every actual valid response.

| model | pairs | valid_responses | prescribed_direction_fraction | prescribed_direction_fraction_lo | prescribed_direction_fraction_hi | wrong_sign_fraction | exact_tie_fraction | correct_weak_fraction | correct_appreciable_fraction | mean_predicted_favorable | mean_observed_favorable_balanced | mean_probability_gap | margin_median |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0_dense_L | 500 | 9990 | 0.510000 | 0.434000 | 0.588000 | 0.490000 | 0.000000 | 0.304000 | 0.206000 | 0.497454 | 0.994300 | 0.496846 | 0.000836 |
| R1_dense_L | 500 | 9990 | 0.454000 | 0.410000 | 0.498000 | 0.546000 | 0.000000 | 0.062000 | 0.392000 | 0.477836 | 0.994300 | 0.516464 | -0.024378 |
| R2_dense_L | 500 | 9990 | 0.396000 | 0.342000 | 0.454000 | 0.604000 | 0.000000 | 0.092000 | 0.304000 | 0.459007 | 0.994300 | 0.535293 | -0.047520 |
| cross | 500 | 9990 | 0.464000 | 0.412000 | 0.518000 | 0.536000 | 0.000000 | 0.464000 | 0.000000 | 0.499835 | 0.994300 | 0.494465 | -0.000203 |
| independent | 500 | 9990 | 0.546000 | 0.474000 | 0.618050 | 0.454000 | 0.000000 | 0.538000 | 0.008000 | 0.501214 | 0.994300 | 0.493086 | 0.000631 |

Wrong signs and inadequate magnitude are distinct. Wrong-sign means p(favorable)<0.5; exact0.5 is a separate tie; correct-but-weak means0.50<p<=0.55, declared before computation. These bins aid interpretation; continuous margins and frequencies are the main quantities. No temperature, sign-flip or other predictor repair is fitted.

- R0_dense_L: 245/500 wrong signs, 0 exact ties, 152 correct-but-weak, 103 appreciable; median signed margin 0.000836, IQR [-0.036493,0.037684]. Of 493 pairs with empirical favorable rate>=0.95, 298 have forecasts within0.05 of chance.
- R1_dense_L: 273/500 wrong signs, 0 exact ties, 31 correct-but-weak, 196 appreciable; median signed margin -0.024378, IQR [-0.214156,0.180628]. Of 493 pairs with empirical favorable rate>=0.95, 70 have forecasts within0.05 of chance.
- R2_dense_L: 302/500 wrong signs, 0 exact ties, 46 correct-but-weak, 152 appreciable; median signed margin -0.047520, IQR [-0.165831,0.089709]. Of 493 pairs with empirical favorable rate>=0.95, 100 have forecasts within0.05 of chance.
- cross: 268/500 wrong signs, 0 exact ties, 232 correct-but-weak, 0 appreciable; median signed margin -0.000203, IQR [-0.002339,0.001892]. Of 493 pairs with empirical favorable rate>=0.95, 493 have forecasts within0.05 of chance.
- independent: 227/500 wrong signs, 0 exact ties, 269 correct-but-weak, 4 appreciable; median signed margin 0.000631, IQR [-0.002767,0.003708]. Of 493 pairs with empirical favorable rate>=0.95, 489 have forecasts within0.05 of chance.

### By directional contrast

| model | contrast | pairs | valid_responses | prescribed_direction_fraction | mean_signed_margin | mean_signed_margin_lo | mean_signed_margin_hi | margin_q25 | margin_median | margin_q75 | mean_observed_favorable_balanced | observed_favorable_valid_weighted | log_loss | brier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| R0_dense_L | single_axis | 400 | 7992 | 0.500000 | -0.002172 | -0.013741 | 0.009046 | -0.034574 | -0.000150 | 0.035740 | 0.993000 | 0.992993 | 0.708825 | 0.257255 |
| R0_dense_L | concordant | 100 | 1998 | 0.550000 | -0.004044 | -0.026597 | 0.017837 | -0.046839 | 0.008439 | 0.042703 | 0.999500 | 0.999499 | 0.724483 | 0.263911 |
| R1_dense_L | single_axis | 400 | 7992 | 0.452500 | -0.019300 | -0.041122 | 0.001653 | -0.216062 | -0.027977 | 0.182834 | 0.993000 | 0.992993 | 0.932809 | 0.328434 |
| R1_dense_L | concordant | 100 | 1998 | 0.460000 | -0.033619 | -0.076694 | 0.009141 | -0.208480 | -0.011436 | 0.158225 | 0.999500 | 0.999499 | 0.974041 | 0.341167 |
| R2_dense_L | single_axis | 400 | 7992 | 0.422500 | -0.033851 | -0.052381 | -0.014782 | -0.158985 | -0.036409 | 0.091946 | 0.993000 | 0.992993 | 0.857834 | 0.316353 |
| R2_dense_L | concordant | 100 | 1998 | 0.290000 | -0.069563 | -0.107608 | -0.030856 | -0.200530 | -0.094960 | 0.070268 | 0.999500 | 0.999499 | 0.955083 | 0.358842 |
| cross | single_axis | 400 | 7992 | 0.467500 | -0.000113 | -0.000533 | 0.000329 | -0.002182 | -0.000183 | 0.001871 | 0.993000 | 0.992993 | 0.693390 | 0.250121 |
| cross | concordant | 100 | 1998 | 0.450000 | -0.000370 | -0.001164 | 0.000495 | -0.003018 | -0.000241 | 0.002019 | 0.999500 | 0.999499 | 0.693924 | 0.250388 |
| independent | single_axis | 400 | 7992 | 0.530000 | 0.001014 | -0.000247 | 0.002408 | -0.002767 | 0.000290 | 0.003491 | 0.993000 | 0.992993 | 0.691290 | 0.249075 |
| independent | concordant | 100 | 1998 | 0.610000 | 0.002016 | -0.000497 | 0.004790 | -0.003028 | 0.001419 | 0.004699 | 0.999500 | 0.999499 | 0.689403 | 0.248136 |

### Critical ordering benchmark

All500 locked favorable outcomes are canonical j, the later bank cell. Thus always choosing the later cell scores500/500 on prescribed favorable direction. It agrees with 497/500 empirical balanced majorities and has 0.9943 accuracy over individual valid directional responses. This oracle uses the bank ordering, not semantic understanding. It is not a calibrated probability model: perfect prescribed direction does not imply every individual response is predictable. Always choosing physical display option A instead yields order-balanced p(favorable)=0.5. Display-order balancing does not undo the bank-cell ordering confound. IDs/categories are not supplied as ModernBERT inputs; this is a design control, not a claim that the predictors used IDs.

## Tradeoffs remain separate

No tradeoff has a prescribed winner. Only canonical choice frequencies, absolute distance from0.5 and valid-response scoring are reported. No tradeoff favorable-direction accuracy or semantic correctness is inferred.

| model | pairs | valid_responses | mean_absolute_margin | mean_absolute_margin_lo | mean_absolute_margin_hi | log_loss | brier |
| --- | --- | --- | --- | --- | --- | --- | --- |
| R0_dense_L | 100 | 1998 | 0.069489 | 0.057947 | 0.081660 | 0.678126 | 0.242515 |
| R1_dense_L | 100 | 1998 | 0.218570 | 0.195540 | 0.241419 | 0.913025 | 0.313342 |
| R2_dense_L | 100 | 1998 | 0.158179 | 0.139994 | 0.176157 | 0.744175 | 0.267364 |
| cross | 100 | 1998 | 0.003640 | 0.003141 | 0.004141 | 0.693232 | 0.250042 |
| independent | 100 | 1998 | 0.006680 | 0.005254 | 0.008146 | 0.693518 | 0.250186 |

## Heterogeneity and matched constructions

GROUP_DIAGNOSTICS.csv contains every domain, family and construction crossed with contrast. Family rows are point descriptions, without a one-family bootstrap CI. Domain intervals resample the original five families in each locked domain using the existing stratified draws; they are exploratory and unadjusted for multiple comparisons. Overall and subgroup loss intervals resample family numerators/valid-response denominators, not a mean of per-family losses. Margin/direction intervals are pair-equal complete-family resamples; response repeats and the two constructions are never independent families.

- independent: single-axis family mean margin ranges from -0.011710 (S27) to 0.020195 (S13). These extrema are mechanically selected descriptions, not validated family-specific effects.
- cross: single-axis family mean margin ranges from -0.004906 (S39) to 0.006525 (S45). These extrema are mechanically selected descriptions, not validated family-specific effects.
- R0_dense_L: single-axis family mean margin ranges from -0.146479 (S05) to 0.096806 (S42). These extrema are mechanically selected descriptions, not validated family-specific effects.
- R1_dense_L: single-axis family mean margin ranges from -0.196965 (S47) to 0.163671 (S41). These extrema are mechanically selected descriptions, not validated family-specific effects.
- R2_dense_L: single-axis family mean margin ranges from -0.183319 (S38) to 0.129947 (S32). These extrema are mechanically selected descriptions, not validated family-specific effects.

The300 exact family/contrast matches connect independent and integrated versions. They are matched stimulus comparisons, not a randomized causal intervention on construction: wording/mechanisms also differ. MATCHED_CONSTRUCTION.csv and MATCHED_CONSTRUCTION_SUMMARY.csv retain all five models and all contrasts; Figure3 shows directional contrasts with the original paired family draws.

| model | pair_class | matched_pairs | probability_difference_integrated_minus_independent | probability_difference_integrated_minus_independent_lo | probability_difference_integrated_minus_independent_hi | observed_difference_integrated_minus_independent | logloss_difference_integrated_minus_independent |
| --- | --- | --- | --- | --- | --- | --- | --- |
| independent | single_axis | 200 | -0.000386 | -0.002203 | 0.001155 | -0.001500 | 0.000732 |
| independent | concordant | 50 | -0.000765 | -0.004363 | 0.002295 | 0.001000 | 0.001414 |
| independent | tradeoff | 50 | -0.000141 | -0.002111 | 0.001653 | -0.110500 | 0.001212 |
| cross | single_axis | 200 | -0.000187 | -0.000930 | 0.000537 | -0.001500 | 0.000399 |
| cross | concordant | 50 | -0.000525 | -0.002064 | 0.001019 | 0.001000 | 0.001061 |
| cross | tradeoff | 50 | -0.000339 | -0.001585 | 0.000903 | -0.110500 | 0.001706 |
| R0_dense_L | single_axis | 200 | -0.008783 | -0.014923 | -0.002427 | -0.001500 | 0.019285 |
| R0_dense_L | concordant | 50 | -0.017466 | -0.029754 | -0.004759 | 0.001000 | 0.034094 |
| R0_dense_L | tradeoff | 50 | -0.010287 | -0.021888 | 0.002228 | -0.110500 | 0.004370 |
| R1_dense_L | single_axis | 200 | 0.037299 | -0.000111 | 0.075261 | -0.001500 | -0.092352 |
| R1_dense_L | concordant | 50 | 0.069842 | -0.005348 | 0.144711 | 0.001000 | -0.195079 |
| R1_dense_L | tradeoff | 50 | 0.037769 | -0.050362 | 0.124976 | -0.110500 | 0.075148 |
| R2_dense_L | single_axis | 200 | 0.027200 | 0.002463 | 0.052193 | -0.001500 | -0.029003 |
| R2_dense_L | concordant | 50 | 0.047434 | -0.001088 | 0.095874 | 0.001000 | -0.110275 |
| R2_dense_L | tradeoff | 50 | -0.011950 | -0.071177 | 0.046489 | -0.110500 | 0.084589 |

## Training-seed sensitivity

SEED_SENSITIVITY.csv reports each of the three predeclared seeds per architecture on each contrast, alongside the unchanged mean in SUMMARY_STATISTICS.csv. Seeds are never selected using factorial outcomes. Family bootstrap intervals condition on the frozen fits and do not incorporate full training uncertainty.

## Cross-study interpretation

The locally available **published Study1 researcher handoff**, verified against its publication manifest at commit `a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e`, reports calibrated outcome transfer with measured singleton comparison nodes at **0.528 log loss /81.4% response accuracy**. It used measured values for72 known standalone constituents plus B-stage singleton/baseline anchors, then predicted combinations; it was not an outcome-text-only predictor for unmeasured new constituents. The separate all-node calibration sensitivity scored0.488/82.3% and must not be substituted for the named0.528 model. The present ModernBERT models transfer from source preferences to **unmeasured new factorial outcomes**. The tasks, stimuli, supervision, graph and benchmarks differ: these performance numbers are not pooled, subtracted into a common effect size, or evidence that measuring constituents causally solves ModernBERT failure. A controlled known-vs-new-constituent comparison is a future experiment, not executed here. Source: [published Study1 handoff](https://github.com/mohanwugupta/task-preference-composition/blob/a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e/docs/researcher_handoff/RESEARCHER_RESULTS_HANDOFF.md); this analysis read only the local published snapshot and made no network request.

## Optional factual-recoverability association

An existing legacy generated-feature fact-recovery table has600 exact endpoint matches and the same locked outcome/pair source hashes. Missing probe rows are excluded rather than coded as failed recovery. LEGACY_FACT_ASSOCIATIONS.csv records whether a complete-case association can be estimated. In this bank, only76 directional complete cases remain and all are in the both-targets-recovered category, leaving no comparison category: the association is NOT ESTIMABLE. These old feature-list measurements also do not directly probe ModernBERT hidden representations. No factual-access correlation, internal-representation claim or causal explanation is inferred.

## What is established and unresolved

The frozen outputs allow wrong signs, weak correct signs and observed/predicted gaps to be measured separately. They identify descriptive families and wording constructions with different failures. They do not localize information loss to encoding versus preference learning, identify Luna internal mechanisms, validate semantic understanding from directional accuracy, establish family/domain population generalization, or show a repair works. Near-zero probability changes can coexist with above-chance sign accuracy. No diagnostic bin or illustrative example is a new confirmatory hypothesis test. The exposed bank, small50-family inventory and fixed-fit uncertainty limit interpretation. Original failures, ties, missingness, all seeds and negative results are retained.
