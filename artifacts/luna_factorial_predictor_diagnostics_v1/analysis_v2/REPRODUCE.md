# Offline reproduction

Use the existing ModernBERT Pixi lock, no installation/network required:

    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m pytest luna_factorial_predictor_diagnostics/test_diagnostics.py -q
    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --out <new-version-directory>
    luna_pairwise_cross_encoder/.pixi/envs/default/bin/python -m luna_factorial_predictor_diagnostics.analysis --verify <completed-directory>

The output directory must be new; partial/previous outputs are never overwritten. Verification independently regenerates all600 pair records, summaries, group/matched-construction estimates and48 original factorial model/contrast log-loss/Brier totals from frozen forecasts and raw valid counts. Their canonical numerical fingerprint must match exactly. Figure PDF metadata timestamps need not be byte-identical across a fresh render; original sealed figures are checked by hash.

INPUT_AUDIT.json records exact original prediction/evaluation/provenance/input seals, source hashes and local commit references, including the published composition handoff. SUPPLEMENTARY_INPUT_HASHES.json covers raw illustrative receipts and the optional legacy probe join. CODE_HASHES.json and OUTPUT_SEAL.json protect the implementation and outputs. Original source/evaluation hashes are rechecked after analysis.

The script uses only saved forecasts; no model weights, encoder inference, fitting, optimization, preferences or paid resources. Socket connections/name resolution are disabled before analysis. All I/O is local; even the linked composition source is read from its local published snapshot. Existing retained16 model checkpoints and historical artifacts are untouched. No Git fetch, API request, RunPod launch or remote source lookup is part of this analysis.

Equal-order probabilities are diagnostic; valid-response physical-order predictions score log loss/Brier. Missing observations reduce the denominator; they never become negative choices. Exact probability0.5 ties are kept separate, and observed ties retain the original count-based definition. The family bootstrap uses the original10,000 domain-stratified draws and shared resamples for paired construction differences. This conditions on fixed fitted models; individual-seed sensitivity is reported separately. Family-specific rows have no artificial one-family CI. Diagnostic thresholds/examples were fixed in PLAN.lock.json before numerical computation.
