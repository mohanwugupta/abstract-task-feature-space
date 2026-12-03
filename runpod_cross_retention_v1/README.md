Checkpoint retention v1, explicitly approved after study completion.

Keep16 immutable weights: six final predictors (two architectures x three
seeds) and ten selected category-fold checkpoints (two architectures x five
folds). Select strictly from the sealed source-only selection and final-fit
records. Do not use evaluation results to choose retention. Preserve every
original nonweight artifact, validation forecast, metric, configuration and
historical seal/hash, including failed runs and negative results.

Before any removal, verify the exact keepers and removal candidates against
the original delivery manifest. Do not follow symlinks or touch other studies,
the shared pretrained model pool, inputs or derived scientific results. Preserve
nonweight smoke archive contents in verified metadata-only archives. Explicit
approved-path manifests cover local hardlink aliases and permanent objects.

Historical EPOCH_SEAL files intentionally still name pruned weights: the old
full-weight verifier is expected to fail for the52 removed epochs. Do not edit
those seals to hide removal. Use the new retention-aware read-only verifier:

    python -m runpod_cross_retention_v1.retention --plan <PLAN.json> --run <final-run>

It checks all16 retained weights, absence of52 pruned canonical weights, and
all original nonweight delivery artifacts. Exact copies of retained weights
exist in independent local storage and original permanent storage; weights
are never committed to Git. The repository's retention manifest names every
weight's expected hash and permanent path. Restore16 weights before verifying
from a fresh checkout. The original full68-checkpoint verification receipt
is historical evidence, not a claim that all68 are still retained.

Operations use a short2-vCPU Pod, a30-minute watchdog, exact owned-Pod shutdown,
and the existing cumulative$20 cap. CPU only; no inference, training, new
preferences or changes to frozen numerical results. The remote worker records
pre-deletion verification and a permanent pruning receipt. The local prune
runs only after the independent permanent keeper verification succeeds.
