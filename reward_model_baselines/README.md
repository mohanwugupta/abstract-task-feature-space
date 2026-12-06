# External reward-model outcome scoring v1

Implementation/preflight for `PRD_RunPod_Reward_Model_Outcome_Scoring_v1.md`. **No GPU, reward checkpoint download, shared write, source RM fit or RM evaluation has run.** All new software is isolated here; outputs are in `artifacts/reward_model_outcome_scoring_v1/preflight_v1/`. Historical experiments are unchanged.

- [Researcher handoff](RESEARCHER_HANDOFF.md): verified counts, methods, limitations and next gates.
- [RunPod guide](RUNPOD_GUIDE.md): pinned environment, future pilot/full stages, billing and durable sync.
- [Model-pool proposal](MODEL_REGISTRY_PROPOSAL.md): draft only, not sent or applied.
- [Scratchpad](SCRATCHPAD.md): decisions and evidence.

From this directory, with Pixi 0.85.0:

```bash
pixi install --locked
pixi run --locked test
pixi run --locked prepare
pixi run --locked preflight
pixi run --locked verify
```

`prepare` requires the verified local original artifacts, including the later 50-family release; the public default branch alone is insufficient. Use the sealed prepared bundle on RunPod. Public tokenizer/config downloads (no weights) are already present locally; tokenizer JSONs and environments are deliberately not committed. Metadata must be restored at the exact pinned revisions/hashes for a fresh clone, or supplied through the prepared bundle.

Every experiment CLI command disables network access and HF auto-downloads. `scripts/fetch_public_metadata.py` was a one-time public planning fetch, separate from experiment execution, and refuses to overwrite its lock. Actual checkpoint placement is a separately authorized maintainer action. All `score` commands require a scoped approval record; a RunPod key alone grants no execution authorization.

The test suite includes tiny randomly initialized Llama/Qwen3 classifiers and a complete synthetic downstream exercise. Their outputs are software fixtures in temporary directories, never scientific RM results. Future real results/three figures are emitted only after complete scores, source-fit/forecast sealing and evaluation. No illustrative result figures are substituted at preflight.

For the delivered preflight, `CURRENT_PREFLIGHT.json` selects the v2 code/package seal. The earlier local code/first archive remains preserved; a packaging-only omission of test logs was corrected. Use `PREFLIGHT_BUNDLE_v2.tar.gz` and its fresh-directory verification receipt. `verify` checks the current delivery seal as well as data/tokenizer/reference seals.
