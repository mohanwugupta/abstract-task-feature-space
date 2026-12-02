# Verification and staged reproduction

From the research repository root, install the dedicated environment from its committed lock, then verify in one command:

```bash
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml cross-verify --originals
```

Use `--originals` only on the original host with the exact raw files. On another host, omit it: verification then covers the sealed portable exports and code/config/test evidence without claiming a raw-source recheck.

The source audit and fresh CPU tests can be reproduced before freezing a **new** preflight directory:

```bash
python -m luna_pairwise_cross_encoder audit --prepared <new-preflight>
python -m luna_pairwise_cross_encoder.test_gate --prepared <new-preflight>
python -m luna_pairwise_cross_encoder preflight --prepared <new-preflight>
python -m luna_pairwise_cross_encoder verify --prepared <new-preflight> --originals
```

Run these with the isolated interpreter or through Pixi. All tests use temporary random/synthetic fixtures; no weights, preference calls or paid resources. Source changes after an attestation invalidate that version rather than replacing evidence.

Portable execution bundle:

```bash
python -m luna_pairwise_cross_encoder bundle --prepared <preflight> --out <new-bundle.tar.gz>
```

Verify the bundle manifest SHA before extracting into a clean project checkout. It includes code, exact tokenizer metadata, dependency lock and sealed training/evaluation exports, without checkpoint weights or credentials. Targets remain physically separate from the training allowlist. Freeze/evaluation modules are independent of optimizer/selection code.

Real GPU reproduction is intentionally gated. Follow the package `RUNPOD_GUIDE.md`: new explicit smoke and checkpoint approval, independent environment-secret controller/watchdog, actual pool check, exact snapshot hashes, locked environment, both-architecture smoke, measured full-run budget approval, source selection, six final fits, forecast sealing, offline evaluation/report, all-epoch verification and independent durable backup, then owned-Pod deletion/account verification. No existing Skywork budget or completed run is reused as authorization for ModernBERT training.
