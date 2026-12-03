Recovery completed on December 3, 2026.

All20 selection fits and6 final fits are preserved. No training was repeated.
All14,800 forecasts are sealed; frozen evaluation and three figures completed.
Independent verification rechecked all68 actual checkpoint seals, all22 original
source artifacts, complete prediction channels and all six scientific phases.

Two versioned implementation corrections are explicit in the new provenance:
(1) the full swapped population preserves independent-inference batch shapes;
all22 actual trained-model checks had0 error at the unchanged1e-5 tolerance,
while the old subset check reached0.03125;
(2) report table assembly passed a duplicate architecture keyword. The formatting
correction retains every numerical result and is separately sealed.
The original failed training run and partial report run remain unchanged.
Base scientific hashes describe the archived base package; the two external
overlay source hashes are additionally required to reproduce this delivery.

Primary exploratory cross-minus-independent log-loss difference: -0.000285902,
95% fixed-fit50-family interval[-0.002740693,0.002385866]. No clear cross-encoder
advantage. The100-tradeoff bank was previously exposed; this is not prospective
confirmation. Preserve the negative result and do not expand the model search.
The full report also contains original held-out/category generalization, all
seed results, matched legacy baselines, calibration and construction/domain
subgroups. Individual fit uncertainty and fixed-fit bootstrap uncertainty differ.

Read run/report/RESEARCHER_HANDOFF.md and run/report/RESULTS.md.
Three figures each have PNG and PDF versions in run/report/.
Numerical results and fixed bootstrap draws are in run/evaluation/.

Approximate GPU/disk expenditure through inference recovery, including the
original smoke and full run: $1.93240. Both GPU Pods are verified terminated.
The failed capacity request created no Pod. A brief CPU-only upload is used to
archive this completed report in permanent storage; its cost and shutdown
receipts are alongside this document. Persistent storage/request charges are
separate; estimates are not provider invoices. Total authorization remains$20.

Permanent storage reconstruction:
- Original68 weights and original receipts: full_rirarysgmqcyv6/run/
- Sealed inference/evaluation and preserved partial report:
  recovery_8qi4u24rt1kvu0/run/
- Final corrected reports, nonweight metadata, frozen input bundle, patch source,
  receipts and this handoff: recovery_final_v1/SCIENCE_REPORTS_AND_PROVENANCE.tar.gz
All three are under /workspace/results/luna_pairwise_cross_encoder_v1/.
DELIVERY_MANIFEST.json lists each omitted weight's original permanent path and
SHA256; weights are omitted from the compact archive because the full verified
original tree is already permanent and independently backed up. Do not delete
that original tree. A Global readback SHA receipt verifies the final archive.

Reproduction uses the original Pixi lock. On an explicitly authorized GPU Pod,
restore the immutable original run and use the validation_patch module with
a new Pod-bound freeze-only authorization. No model training is needed.
Evaluation stays the frozen original command. Preserve the partial report and
use a fresh versioned copy for the report_patch module. Offline commands:
  python -m runpod_cross_recovery_v1.report_patch <fresh-run-with-sealed-evaluation>
  python -m luna_pairwise_cross_encoder verify --run <run> --originals
Regression tests: python -m pytest runpod_cross_recovery_v1/test_recovery.py
  runpod_cross_recovery_v1/test_report_patch.py -q
No preference responses, outcomes, utility models or research hypotheses were
added. Both methods used the frozen source-only selection; factorial results
were never used to choose model settings or to develop the validation repair.


Checkpoint retention update: the user approved retaining16 weights (six final ensemble members plus ten selected folds,9.54GB). The original68-checkpoint verification is historical;52 unneeded weights were intentionally pruned locally and in permanent storage. All metrics, predictions and original seals remain unchanged. See [retention records](../retention_v1/README.md) and the retention-aware verifier.
