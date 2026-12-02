# Real GPU smoke passed — ModernBERT study

Both architectures passed the frozen20-source-pair smoke on one RTX A5000 at$0.27/hour. Repetition, swapped-pair antisymmetry and checkpoint reload discrepancies were exactly zero. Peak allocation was approximately3.15GB for each; gradients were finite and both models began from identical backbone/head hashes.

The pinned snapshot was installed in approved shared storage and verified by file SHA/readback; the lab model-pool helper passed. Both learned smoke checkpoints and logs were archived to the Global Volume, independently downloaded/hash-verified on the controller, and the Pod was deleted. Fresh account verification confirms it is absent. No other lab Pod was changed.

Estimated GPU plus container-disk cost was$0.01865, not a provider invoice; retained storage/request fees are additional. No new preferences were collected. Full20-fold selection,6 final fits and empirical evaluation/figures have NOT RUN.

Raw one-step timings are not a meaningful architecture speed comparison. The deliberately conservative built-in full-run planning projection is~24GPUhours before checkpoint transfer overhead; it uses warm-start-sensitive short timings, a50% margin, and pessimistic diagnostic throughput that ignores the independent scorer's caching benefit. A new full budget and >24h lab coordination are required before a longer execution window. Proposed cumulative cap$20 including this smoke, with~47GB checkpoint backups; this is not authorized yet.

Only aggregate technical results are published. Data-bearing archives/checkpoints stay in approved private storage/controller copies. Infrastructure registry PR: https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/pull/2 (draft, not merged).
