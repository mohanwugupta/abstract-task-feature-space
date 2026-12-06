# Multi-model pre-spend audit

Offline, create-only reconstruction and audit code based on research revision f817373, not main. Run `python -m icml_preflight.cli --source-root <explicit data checkout> --out <new directory>`. Set BLAS thread counts to1. Requires cached numpy, scipy, scikit-learn, networkx, matplotlib, tokenizers and pytest; exact executed versions are recorded per audit. Do not install/download through this command. It never imports a provider client and disables socket connections in-process.

The code implements audit refits/simulations and a **stub** backend, not the authorized multi-model study. A PASS in the historical replay does not grant study or compute approval. Read `AUDIT_FINDINGS.md` and `IMPLEMENTATION_REQUIREMENTS.md` before further work.
