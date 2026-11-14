# Utility feature-method validation appendix v2

This study uses the existing released Utility Engineering paper data and GPT-4o utility means. It does not collect actual task preferences. The canonical [PRD](../specs/PRD_Utility_Feature_Method_Validation_Appendix_v2.md), [persistent scratchpad](../notes/scratchpad_utility_method_appendix_v2.md), [appendix](../reports/APPENDIX_METHOD_VALIDATION.md) and [researcher handoff](../reports/RESEARCHER_DEBRIEF.md) distinguish historical development from prospective validation.

The versioned run is `artifacts/utility_method_appendix_v2/`; configuration is `configs/utility_method_appendix_v2.json`. Previous artifacts and budget ledgers are read-only. The independent incremental API authorization is $150, with atomic full-stage reservations, exact usage settlement and retained unknown liabilities. Generation uses the existing `gpt-6-luna` low configuration; the separate semantic evaluator uses `gpt-6.1-sol` low. No model substitution or Batch discount is assumed.

## Offline access

```bash
.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix replay
.venv/bin/python -m pytest -q
```

Numerical replay verifies prior source bytes and sealed final predictions without accessing API credentials or unsealing released utility values again. Local inference uses the existing isolated environment at `artifacts/utility_embedding_pca/python_deps/inference_env/bin/python` and commit-pinned MPNet/MiniLM weights. Exact dependency versions are in the run's `verification/` directory.

The main module's `--help` lists all stages. They must be run in order: `audit`, `measurement`, `plan-screen`, blinded reviews/selection, D60 completion and prose controls, `build --stage development`, `develop`, `freeze`, all V120 input plans, `build --stage validation`, `predict`, `score`, `appendix`, `replay`. The handoff includes exact planning, annotation, control and execution commands. Completed final scoring is one-time; reuse saved results for later reporting.

Every paid stage requires two explicit commands:

```text
.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix preflight --stage STAGE --jobs EXACT_PLAN_PATH
.venv/bin/python -m feature_space_pilot.utility_validation.method_appendix execute --execute-live --preflight-hash FRESH_HASH
```

Dry plans/preflights do not access credentials. Do not redispatch a possibly billed request after a timeout. Unknown usage stops the stage and retains the full reservation until provider evidence resolves it. Missing required V120 inputs stop evaluation; they never cause a favorable subset to be selected.

## Decisions to preserve

S24 selected C8+8×2 using semantic yield, validity and reproducibility, without utility labels. D60 representation development retained the simpler original C8×2 PCA baseline (B0): added features and weighting did not improve MAE. The prospective test therefore has no artificial improved-versus-self primary contrast. Its essential prose comparison uses the original-initial-call subset, exactly matched to B0; deeper selected-arm prose remains a separate comparison.

V120 consists of 120 new outcome IDs within represented categories, registered before paid calls with a documented category-balanced fallback. Their targets remain blocked until methods, parameters and all predictions are sealed. The released utilities share a globally estimated preference graph; this is not independent newly collected behavioral evidence or a causal mechanism test. AI semantic reviews are not human annotations.

For a repeatable publication refresh after completed scoring:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_utility_method_appendix.py
```

The wrapper formats saved results only and versions derived publication manifests when supplements change. It preserves the frozen statistical code and all earlier manifests. Principal figures have editable SVG, PDF and PNG versions, with source rows and exact split/unit captions. No actual task-preference experiment starts from any of these commands.
