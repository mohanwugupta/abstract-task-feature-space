Offline diagnostics of the frozen ModernBERT/R0/R1/R2 factorial forecasts.

Current deliverable: artifacts/luna_factorial_predictor_diagnostics_v1/analysis_v3.
The concise entry point is the parent directory's RESEARCHER_HANDOFF.md.

    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m pytest luna_factorial_predictor_diagnostics/test_diagnostics.py -q
    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --out <new-version-directory>
    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --verify artifacts/luna_factorial_predictor_diagnostics_v1/analysis_v3

No installation or downloads. Requires the existing prepared exports and frozen
recovery artifacts plus the local published Study1 composition checkout named
in INPUT_AUDIT.json. The referenced handoff and primary-model table are also
copied into the diagnostic artifact directory for archival interpretation.
No model checkpoints are opened; no predictors, calibration models or new
preference experiments run. Sockets are disabled before analysis. The script
never overwrites a previous result directory.

Probability semantics: both q_plus and q_minus score canonical outcome i;
average them equally, then complement if the locked favorable outcome is j.
The cross-encoder already contains reverse-pair subtraction: do not apply it
again. Use actual physical-order counts/predictions for log loss and Brier.
Invalid/missing observations never become negatives. Tradeoffs have no
prescribed direction. Exact0.5 probabilities remain ties; the descriptive weak
bin is(0.50,0.55]. Family resampling uses the original10,000 stratified draws.

The optional factual-probe join checks exact endpoint IDs and locked source
hashes. Missing probes are excluded, not treated as failed recovery. Only76
directional complete cases remain and all are both-recovered, so the
association is not estimable. These legacy feature probes do not directly
measure ModernBERT internal factual access.

An initial raw-audit selector confused replicate1 with the first of five waves;
a regression now selects the earliest scheduled slot per pair/order. The
completed primary numeric tables are identical across preserved attempts. The
final report explicitly records the optional association's lack of variation.
No methodological threshold or forecast was tuned using diagnostic results.
