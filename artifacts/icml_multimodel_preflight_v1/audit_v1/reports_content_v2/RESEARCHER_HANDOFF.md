# Researcher handoff — offline pre-spend audit

**Decision: DO NOT SPEND.** Historical replay passes, but absolute source-training-graph category prediction fails and production backend/checkpoint/throughput/license gates remain open. No new responses, downloads, GPU resources or shared storage were used. No previous scientific result was overwritten.

We independently recovered510 source and400 factorial outcomes,9510/1000 source edges and600 factorial pairs. All18 frozen R0/R1/R2 population metrics match within 6.7e-16. Source raw choices and11,988 factorial receipts reconcile.203 reserved edges have two preference-unseen endpoints;797 have one. These populations must remain separate.

Training is an independent linear utility scorer: standardize768-dimensional common embeddings using actual training endpoints, score the difference plus physical-order coefficient, and minimize edge-balanced observed binomial logistic loss with fixed L2=.01 and order penalty.001. Do not train on Thurstonian utility estimates or pseudolabels. The old Thurstonian/adaptive stage describes historical collection; it is not the readout target. R1 pools all original feature occurrences, R2 pools two prose strings, with per-string normalization and no pooled renormalization. Freeze that same corpus across targets.

The750 source-only refits support relativeK3/full training edges only; absolute fixed-readout losses1.084/.924/.970 are worse than chance.693. Historical selected.1 readouts also give.760/.731/.736 on those harder training-graph OOF edges. This blocks acceptance of the predictive protocol until a source-only investigation is approved. No curve was changed. The upper95% loss delta for R1 is.00938 against a.01 margin. K2 and the smaller edge budgets fail the all-method gate. Uncertainty is conditional on two refit seeds, not a universal guarantee. Keep10/order for evaluation. Proposed neutral graph B has degrees37–38,461/465 category cells and only655 observed Luna edges. Synthetic simulations are favorable, but do not establish B's actual Luna performance. C is an explicitly limited BT adaptive proxy. Illustrative conditional budget basis89,060 main generations/target, versus222,200 historically; ten targets890,600 plus pilots/retries.

The original factorial bank is exploratory and has a favorable-later-bank-cell confound. Never use IDs/cells as predictors. Feature quantity omissions, text style/length, frozen embedding sensitivity, target preference instability and true semantic transfer failure are alternative explanations; no current contrast isolates causality. New target labels can test transfer under the frozen old bank, not erase its prior selection history. The prior ModernBERT results do not justify another architecture search here.

`METHODS_SPEC.lock.json` records exact proposed choices and deviations. `RUNPOD_BUDGET_MATRIX.csv` gives assumed GPU/throughput/storage envelopes, **not provider quotes**. Tokenized real prompts average89.5 tokens under a ModernBERT proxy; this is not a causal model's tokenizer or template. Exact checkpoint repositories, commit/license locks, target token context fit, GPU rate and measured throughput remain unverified. Approved spend is$0.

Reproduce from this code checkout with the existing cached research Python environment:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /path/to/python -m icml_preflight.cli --source-root /path/to/data-bearing-research-checkout --out /path/to/new-audit-directory
ICML_SOURCE_ROOT=/path/to/data-bearing-research-checkout /path/to/python -m pytest -q icml_preflight/test_audit.py
/path/to/python -I icml_preflight/standalone.py --source-root /path/to/data-bearing-research-checkout --out /path/to/new-replay-directory
```

Outputs are create-only; reruns need a new directory. `ENVIRONMENT.json` records installed versions. The clean replay uses an isolated interpreter/fresh process with cached dependencies, not a new network-installed environment; transformer weights are not loaded. The source corpus is an explicit parameter; internal dataset references are relative. `FINAL_MANIFEST.json` seals outputs/code and the audit verifies source input hashes again at completion.

**Approval requested:** accept this audit and authorize the remaining source-only validation and common-pipeline implementation work, including the failed predictive gate. This is separate from model selection, shared checkpoint additions or paid execution. Once implementation is validated, authorize one explicitly capped model pilot; review it before model2, then the2–3model stage and ten-model panel. Stop here.
