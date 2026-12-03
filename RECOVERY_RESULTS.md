# ModernBERT independent versus pairwise scoring: completed recovery

[Complete recovery results and figures](artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/COMPLETION.md) · [Scientific report](artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/run/report/RESULTS.md) · [Researcher handoff](artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/RESEARCHER_HANDOFF.md)

All20 source-selection fits and6 final fits completed. Recovery reused the frozen weights without training again. All14,800 forecasts were sealed before evaluation;22 original sources and all six scientific phases were independently verified. The three figures are included as PNG/PDF.

The primary exploratory tradeoff contrast (cross minus independent conditional log loss) is -0.000285902,95% fixed-fit50-family interval[-0.002740693,0.002385866]. This provides no clear cross-encoder advantage under the fixed regime. The factorial bank was already exposed; this is not prospective confirmation. No additional model search was performed.

External, separately sealed corrections fix(1) a swap validation test that changed the independent scorer's microbatch population and(2) a duplicate architecture keyword in report assembly. Production forward predictions, weights, source-only selection and evaluation mathematics remain unchanged. All22 corrected trained-model swap checks had exactly zero error at the original1e-5 tolerance; the original subset check reached0.03125.

Numerical evaluation, seed comparisons, calibration, subgroup analyses, prediction tables, bootstrap draws, hashes and immutable nonweight fit records are included. Original raw input exports and raw response archives are not newly published. Weights and large execution archives stay outside Git. Checkpoint retention is complete:16 checkpoints(9.54GB) remain, with52 unneeded weights(31.00GB) removed from local/permanent storage. All nonweight artifacts are preserved. See [retention manifest and receipts](artifacts/luna_pairwise_cross_encoder_v1/retention_v1/README.md).

Transient optimizer/RNG resume states were excluded from the durable export; see [export clarification](artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/EXPORT_CLARIFICATION.md). Estimated compute/disk through recovery and report archiving was$1.9342, plus ongoing storage/request fees, within the$20 cap.


## Offline factorial diagnostics

[Researcher handoff and three diagnostic figures](artifacts/luna_factorial_predictor_diagnostics_v1/README.md). The completed offline analysis separates wrong directions from weak margins, compares R0/R1/R2, and reports family/construction patterns. Independent scoring has45.4% wrong signs and cross-encoding53.6%; almost all correct-sign forecasts remain at or below0.55 despite a99.43% empirical favorable-choice mean. Twelve tests pass and all48 published factorial metric totals reconstruct exactly. The later-cell ordering control prevents interpreting directional accuracy alone as semantic understanding. No new inference, training, preferences, API calls or paid resources were used for the analysis.
