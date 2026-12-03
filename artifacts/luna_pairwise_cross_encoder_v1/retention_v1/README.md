# Checkpoint retention complete

Retained16 checkpoints: six final ensemble members and ten selected category-fold models, totaling9,537,190,592bytes (9.54GB). See RETAINED_MODELS.csv for exact roles, paths and hashes.

Removed52 unneeded weights totaling30,995,869,424bytes (31.00GB) from permanent storage, plus the1,110,385,067-byte duplicate smoke archive. Its metadata is preserved in a verified small archive. Locally,258 redundant hardlink/copy paths and two weight-bearing smoke archives were removed; exactly16 weight files remain.

All331 nonweight scientific artifacts and22 original sources remain byte-identical. Selection, predictions, evaluation, reports, figures and original hashes/seals are unchanged. Intentional pruning is recorded separately rather than rewriting history. Original full68-checkpoint verification receipts are historical.

Use the read-only retention-aware verifier after restoring the16 weights from permanent storage:

    python -m runpod_cross_retention_v1.retention --plan artifacts/luna_pairwise_cross_encoder_v1/retention_v1/RETENTION_MANIFEST.json --run artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/run

The permanent plan, predelete verification, pruning receipt and metadata-only smoke archive are under /workspace/results/luna_pairwise_cross_encoder_v1/retention_v1/. A notice beside the original compact recovery archive points to this policy. All model weights remain outside Git, with independent local and permanent copies. The CPU-only maintenance Pod is terminated. No scientific computation or additional model search was performed.
