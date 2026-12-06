# Source-only sample-efficiency audit

The plan was frozen before refits in `PLAN.lock.json`: K={1,2,3,5,10}, edge budgets 1,000/3,000/all available per category-held-out fit, seeds 20261203/4. Five shared category folds give each of the 9,510 original observed training edges exactly one out-of-fold prediction, with the designated endpoint category excluded from training. The 1,000 reserved edges and 600 factorial labels never select K or the edge budget.

All 750 fits converged without numerical flags. R0/R1/R2, log character length and numeric-preserving word-TFIDF use the same nested response-slot and edge subsamples. Invalid historical responses remain missing. Scaling and TFIDF vocabulary use actual training endpoints only. A fixed L2=.01 was chosen before curves, with order penalty .001; there is no inherited full-data hyperparameter tuning. This is the proposed common fixed estimator, not a retuned historical estimator.

**Relative sampling candidate only: three source responses per physical order; retain the full 9,510-edge design. Absolute predictive adequacy FAILS.** The prespecified upper 95% paired loss-increase margin .01 is met for all three representations first at K3. K2 fails for R1 and R2. Neither smaller edge budget meets the corresponding .02 margin for all principals. Keep 10 per order for reserved/factorial evaluation: these curves do not establish the repeatability of new target factorial choices.

| Representation | Full-edge K | Source CV log loss | Category bootstrap 95% CI | Seed SD | Majority direction | Confidence |
|---|---:|---:|---:|---:|---:|
| R0 | 1 | 1.08571 | [0.93329, 1.24480] | 0.00944 | 0.555 | 0.800 |
| R1 | 1 | 0.93545 | [0.82644, 1.05857] | 0.00179 | 0.558 | 0.761 |
| R2 | 1 | 0.97723 | [0.88582, 1.07456] | 0.00861 | 0.563 | 0.784 |
| length | 1 | 0.69457 | [0.68871, 0.70080] | 0.00008 | 0.525 | 0.530 |
| numeric_tfidf | 1 | 0.69456 | [0.68833, 0.70148] | 0.00014 | 0.522 | 0.534 |
| R0 | 2 | 1.08375 | [0.93029, 1.24795] | 0.01696 | 0.554 | 0.800 |
| R1 | 2 | 0.93150 | [0.82202, 1.05181] | 0.00646 | 0.558 | 0.759 |
| R2 | 2 | 0.97488 | [0.88674, 1.06757] | 0.00581 | 0.562 | 0.784 |
| length | 2 | 0.69457 | [0.68891, 0.70049] | 0.00004 | 0.525 | 0.529 |
| numeric_tfidf | 2 | 0.69453 | [0.68855, 0.70117] | 0.00009 | 0.525 | 0.533 |
| R0 | 3 | 1.08111 | [0.92897, 1.24449] | 0.01256 | 0.553 | 0.799 |
| R1 | 3 | 0.92833 | [0.81873, 1.04885] | 0.00170 | 0.558 | 0.757 |
| R2 | 3 | 0.96924 | [0.88347, 1.06183] | 0.00280 | 0.562 | 0.783 |
| length | 3 | 0.69455 | [0.68924, 0.70028] | 0.00006 | 0.525 | 0.529 |
| numeric_tfidf | 3 | 0.69455 | [0.68867, 0.70117] | 0.00000 | 0.524 | 0.532 |
| R0 | 5 | 1.08115 | [0.92914, 1.24310] | 0.00808 | 0.552 | 0.798 |
| R1 | 5 | 0.92516 | [0.81626, 1.04708] | 0.00307 | 0.557 | 0.756 |
| R2 | 5 | 0.96773 | [0.88265, 1.06125] | 0.00221 | 0.562 | 0.783 |
| length | 5 | 0.69453 | [0.68924, 0.70019] | 0.00003 | 0.525 | 0.528 |
| numeric_tfidf | 5 | 0.69454 | [0.68879, 0.70103] | 0.00003 | 0.521 | 0.532 |
| R0 | 10 | 1.08440 | [0.92931, 1.24923] | 0.00000 | 0.551 | 0.799 |
| R1 | 10 | 0.92442 | [0.81729, 1.04870] | 0.00000 | 0.559 | 0.756 |
| R2 | 10 | 0.97015 | [0.88550, 1.06335] | 0.00000 | 0.562 | 0.783 |
| length | 10 | 0.69455 | [0.68919, 0.70027] | 0.00000 | 0.525 | 0.529 |
| numeric_tfidf | 10 | 0.69455 | [0.68864, 0.70115] | 0.00000 | 0.520 | 0.532 |

Chance log loss is0.693147, Brier .25. At full K10 the fixed readouts score R0=1.08440, R1=.92442, R2=.97015, all worse than chance; even their conditional category intervals are above chance. The length/lexical controls remain near chance. Thus stable relative curves do not justify full-study readiness. Independently replaying the historically selected penalty .1 models on these same training-graph OOF edges still gives losses .76007/.73058/.73579. A fresh optimizer check at the already selected historical configuration agrees within 1.2e-5 logits; no curve was retuned. Historical adaptive training edges are harder and differently selected than reserved edges, and fixed regularization also differs; neither contrast identifies a causal explanation. `CURVES.csv` and figures include both lexical controls; all fit metadata and frozen OOF logits are retained. The plotted seed SD is combined response/edge-subset variation over two refits, not a reliable population variance estimator. Category bootstrap uses endpoint multiplicities (one if same category, product if different), preserving the dependence induced by shared categories. It conditions on the fitted replicas, so excludes much of model-training and graph uncertainty. The noninferiority margin and descriptive 95% intervals were fixed for this audit, but are not a powered ten-target equivalence study.

Graph A degrees range 4–58 and covers 452/465 category cells. Neutral graph B has degrees 37–38 and covers 461/465; it is connected and excludes every reserved edge. Only 655/9,510 B edges have observed Luna responses. The three synthetic BT targets favor B over A in expected reserved loss; adaptive C is a declared proxy and sometimes improves direction while worsening calibration. These simulations do not prove behavioral efficiency for real target LLMs.

B remains a provisional neutral design, not an accepted full-study recommendation. Resolve absolute predictive adequacy with a separately specified source-only validation protocol before accepting the common method; do not retune on reserved/factorial labels. Use B only after independent pilot and source-only design checks. The K3 result is established on historical Luna graph A, not B or other models. RestoringK 10 remains the conservative fallback if the pilot cannot substantiate the economy. Do not use known factorial labels to decide. A uniform K3 across all three stages would require 66,660 calls; the recommended source K 3/evaluation K 10 requires 89,060, versus 222,200 historical calls per target. Pilot 440 and explicit failure allowances are additional.
