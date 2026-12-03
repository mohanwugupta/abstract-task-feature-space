Completed December 3, 2026.

The full study and inference recovery are complete. No model was retrained.
All14,800 forecasts and the original evaluation are sealed, all68 immutable
checkpoint files and22 original source artifacts verified. Three figures were
generated and visually inspected. The negative result is preserved:
cross-minus-independent log loss -0.000286,95% fixed-fit family interval
[-0.002741,0.002386], providing no clear cross-encoder advantage.

- [Scientific results](run/report/RESULTS.md)
- [Researcher handoff](RESEARCHER_HANDOFF.md)
- [Export limitation clarification](EXPORT_CLARIFICATION.md)
- [Independent scientific verification](INDEPENDENT_VERIFICATION.json)
- [External overlay verification](OVERLAY_VERIFICATION.json)
- [Permanent archive readback receipt](GLOBAL_ARCHIVE_VERIFIED.json)
- [Cost accounting](TOTAL_COST_ACCOUNTING.json)
- [Fresh account verification](FINAL_ACCOUNT_VERIFICATION.json)

The swap-check correction preserves full population/batch shapes and retains
the original1e-5 tolerance; all22 trained-model checks were exactly0. A second
formatting-only correction fixed a duplicate architecture keyword while
assembling the report. Both overlays are explicit and sealed. Selection,
weights, predictions and evaluation were not altered by report assembly.
Original failures and partial figures remain in their original versioned trees.

The compact13MB archive is stored at
/workspace/results/luna_pairwise_cross_encoder_v1/recovery_final_v1/
SCIENCE_REPORTS_AND_PROVENANCE.tar.gz. Original weights remain in their
verified permanent tree and independent controller backup; the archive's
manifest lists all paths and hashes. The export clarification is also stored
alongside the permanent archive. Transient optimizer/RNG resume files are not
retained; fixed-weight inference remains reproducible.

All owned GPU and CPU Pods are confirmed absent or terminated. Estimated
compute/disk total$1.93420 including smoke/full/recovery/archive is below the
$20 total cap. Persistent storage/request fees are separate; these are estimates
rather than provider invoices. No new preferences or outcomes were collected.


Checkpoint retention update: the user approved retaining16 weights (six final ensemble members plus ten selected folds,9.54GB). The original68-checkpoint verification is historical;52 unneeded weights were intentionally pruned locally and in permanent storage. All metrics, predictions and original seals remain unchanged. See [retention records](../retention_v1/README.md) and the retention-aware verifier.
