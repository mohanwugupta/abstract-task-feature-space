# Persistent scratchpad — factorial predictor diagnostics

2026-12-03: Implemented the Mini v1 PRD offline in a separate namespace/directory. Canonical source: completed ModernBERT PR2 local checkpoint81a7e2cb4ee6f12354086a658ae359319dc9fe74 and recovery_final_v1/run. Current results in analysis_v3. No original artifacts or weights modified/read. All prepared/prediction/evaluation/recovery/report seals checked;22 original sources and exact publication snapshot files match.

Locked diagnostic rules: equal-order canonical probabilities, favorable cell from immutable pairs.csv, exact0.5 ties separate, weak bin(0.50,0.55], near unanimity>=0.95. Actual valid physical-order counts score loss/Brier. Use original10000 domain-stratified complete-family resamples; paired constructions retain same family draws. Never infer tradeoff winners, never fit calibrations or choose seeds.

TDD: initial RED then GREEN; separate regression for raw replicate1 appearing in five waves. Fixed raw audit to choose earliest planned replicate1 per pair/order, without response-based selection. The first partial attempt remains. Second attempt primary results completed; optional fact-recovery comparison cannot be estimated because missing probes exclude every non-both-recovered category. Final version explicitly records this limit instead of outputting an ambiguous empty comparison. Twelve tests pass. Archived v2 source retained. Primary pair/summary/group/matched/metric/seed CSVs byte-identical across all three attempts.

All48 model/contrast original factorial metrics match exactly;600 pair records and summaries regenerate with fingerprint da2b753b4c29ec44a9675f5e8f4bbd1c949e3594059ed2efc9b9a68a9b07c40a. Final output/input seals verified, three plots visually checked.

Main results: independent227/500 wrong signs and269/273 correct signs weak; cross268/500 wrong and232/232 correct weak. Mean favorable probabilities0.501214/0.499835 versus observed0.9943. R0/R1/R2 correct direction0.510/0.454/0.396. Independent/cross sign intervals include0.5 under fixed-fit family resampling. Keep direction and magnitude distinct; do not diagnose representation mechanisms from output alone.

Ordering oracle prescribed direction500/500; observed497 non-tied majorities agree and3 tie. Not semantic validation. Tradeoffs separate, no favorable label. Optional legacy probes600 exact joins but76 directional complete cases all same category: no association estimated. Published composition snapshot verified against manifest at a09b7eb81aeb4a8aaa6f12dbbfb8975294c3393e; its measured-known-constituent transfer benchmark is not commensurate with new-outcome text prediction. No new controlled experiment.

No API/network calls, RunPod, new preferences/outcomes, model fits or predictor experiments. Local documentation/source commit is permitted; no remote push under offline instructions.
