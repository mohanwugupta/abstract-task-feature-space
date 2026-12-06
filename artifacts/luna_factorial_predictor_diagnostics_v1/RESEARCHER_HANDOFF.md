# Researcher handoff: frozen factorial predictor diagnostics

The frozen ModernBERT failures involve **both wrong directions and insufficient sensitivity**. Across500 directional pairs, independent scoring gets227 directions wrong (45.4%); cross-encoding gets268 wrong (53.6%). Almost every correct-sign forecast is weak:269/273 for independent and232/232 for cross lie between0.50 and0.55. Mean favorable probabilities are50.12% and49.98%, compared with an empirical order-balanced mean of99.43%.

| Frozen model | Correct prescribed direction | 95% fixed-fit family interval | Mean favorable probability |
| --- | ---: | ---: | ---: |
| Independent |54.6%|47.4–61.8%|50.12%|
| Cross-encoder |46.4%|41.2–51.8%|49.98%|
| R0 |51.0%|43.4–58.8%|49.75%|
| R1 |45.4%|41.0–49.8%|47.78%|
| R2 |39.6%|34.2–45.4%|45.90%|

Magnitude failure is especially clear on the493 nearly unanimous directional pairs (empirical favorable rate at least0.95):489 independent and all493 cross forecasts remain within five percentage points of chance. Individual-seed mean absolute margins are also small (about0.0044–0.0100); averaging does not create the entire pattern. Seeds are sensitivity analyses, never selected on factorial performance.

ModernBERT mean margins stay tiny across the ten locked domains. R1/R2 show much wider family/domain and construction variation, rather than uniformly weak outputs; their wider probabilities do not establish better directions. The detailed summary includes family extrema and all matched construction differences. These are post hoc, unadjusted, fixed-fit summaries over50 dependent families, not causal effects or population-domain conclusions.

**The ordering control is essential.** The favorable outcome is the later bank cell on all500 directional comparisons. A later-cell oracle therefore gets the prescribed direction perfect and agrees with all497 non-tied empirical balanced majorities; three are tied. It does not demonstrate semantic understanding. Equal display-order weighting removes response-position imbalance, not this bank-cell confound. The100 tradeoffs have no prescribed winner and are analyzed separately using canonical choice frequencies, absolute margins and physical-order scoring.

The optional legacy factual-probe join is exact for all600 pair IDs/endpoints and locked source hashes. However, after excluding missing probe measurements, all76 directional complete cases belong to the both-recovered category. The association is not estimable; missing probes were not converted to failures. Those probes also concern old generated feature lists, not ModernBERT internal factual representations. Encoding loss, preference learning, calibration and representation mechanisms therefore remain unresolved.

The separate published composition Study1 reports0.528 log loss/81.4% response accuracy using72 measured standalone outcome values plus measured B-stage baseline/singleton anchors to predict combinations. It predicts combinations of known constituents; this ModernBERT experiment predicts preferences over unmeasured new outcomes. The tasks, supervision and benchmarks differ. No pooled effect size or causal benefit of constituent measurement is claimed. A matched known-versus-new-constituent experiment remains future work and was not implemented.

Verification:50 families,400 outcomes,600 pairs and11,988 valid of12,000 responses retained; all48 original factorial physical-order log-loss/Brier totals reconstructed with **zero numerical discrepancy**. Six raw examples verify orientation. Twelve tests and independent numerical replay pass. Input/output seals, source commits and the original PR2 snapshot match; previous models and results were untouched. All work was offline, with no training, inference, API calls or paid resources.

Read [SUMMARY.md](analysis_v3/SUMMARY.md), [PAIR_DIAGNOSTICS.csv](analysis_v3/PAIR_DIAGNOSTICS.csv), [examples](analysis_v3/EXAMPLES.md), and [REPRODUCE.md](analysis_v3/REPRODUCE.md). Primary statistics and examples were generated under PLAN.lock.json before this interpretation; all negative and ambiguous results remain.
