Full ModernBERT execution operators, cumulative authorized cap $20.

These operators live outside the frozen scientific package. They reuse the
verified pinned ModernBERT cache and immutable real smoke run; no additional
model search, preference collection, or changes to training are permitted.

One smoke-tested A5000 at at most $0.35/hour; 23.5-hour absolute Pod window,
20-hour science cutoff, remaining time reserved for backups/shutdown. This stays
below the lab's >24-hour coordination threshold. No automatic replacement Pod.
Prior-study reserve $0.50, new compute ceiling $8.50, disk/storage/request
allowance $11.00. Total ceiling $20.00 including earlier smoke. Estimates are
not invoices; account for persistent storage separately in final handoff.

A detached controller and a separate watchdog inherit RUNPOD_API_KEY only as an
environment secret. Only the transient SSH public key is sent to the Pod.
Scientific input exports transfer privately by pinned SSH, never GitHub.

Completed epoch seals trigger Global Volume readback-verified backup. The
controller concurrently downloads and hashes independent local copies. Partial
epoch weights and mutable optimizer scratch are excluded. Exact original frozen
stages run select -> final-fit -> freeze -> evaluate -> report -> verify. The
controller independently verifies actual checkpoints, all prediction channels,
and the 22 original source hashes before owned-Pod shutdown. Failures preserve
completed artifacts and stop; no result-dependent retry/selection.

Run from project root using an environment containing RUNPOD_API_KEY:

    python -m runpod_cross_full_ops_v1.launch artifacts/luna_pairwise_cross_encoder_v1/full_live_v1

Use caffeinate and a detached process for unattended execution; the wrapper does
not need an active chat session. Keep the external controller computer online.
Progress, backup inventory, cost accounting and shutdown receipts are written
under the versioned run root. All training scientific commands use locked Pixi.
