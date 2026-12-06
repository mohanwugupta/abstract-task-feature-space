# Luna factorial predictor diagnostics

Current completed analysis: **analysis_v3**.

[Concise researcher handoff](RESEARCHER_HANDOFF.md) · [Detailed summary](analysis_v3/SUMMARY.md) · [600-pair diagnostics](analysis_v3/PAIR_DIAGNOSTICS.csv) · [Reproduction](analysis_v3/REPRODUCE.md)

Both wrong preference directions and inadequate magnitudes contribute to the frozen ModernBERT failures. Their mean favorable probabilities are about50%, while Luna's observed mean is99.43%. R0/R1/R2 do not establish reliable directional performance either. This is an exploratory diagnosis of an exposed bank, not an internal-mechanism or causal claim.

- Figure1: [favorable-choice calibration](analysis_v3/figure1_favorable_choice_calibration.png)
- Figure2: [signed margin distributions](analysis_v3/figure2_signed_margin_distributions.png)
- Figure3: [domain and matched-construction differences](analysis_v3/figure3_domain_and_construction.png)

All three have publication PDF versions. Original forecasts, models, inputs and prior results are unchanged. Twelve tests pass. Numerical replay exactly reproduces all600 records/summaries and48 original factorial log-loss/Brier totals.

Analysis attempts are preserved: `analysis` stopped at raw-example auditing because replicate1 repeats across five waves; `analysis_v2` completed the primary analysis but needed a clearer not-estimable label for the optional fact-recovery association. Its source snapshot is in preflight/source_v2. `analysis_v3` is final. The seven primary numerical CSVs are byte-identical across all attempts; only raw-audit selection and reporting/optional-association status were corrected.

No training, predictor inference, model search, API calls, network lookup, paid resources, outcomes or preferences were added. Composition-study context uses the verified local published snapshot, with reference documents copied here. No GitHub push was performed under this offline task.
