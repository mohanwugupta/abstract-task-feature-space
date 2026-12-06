# Reward-model outcome scoring v2 — FP32 computation

This is a separate version of `reward_model_baselines`, preserved unchanged. Its only scientific scoring amendment is the tested numerical correction: original pinned BF16 checkpoint parameters with FP32 embedding outputs, activations and linear arithmetic. Eager attention and disabled TF32 are retained. Same two Skywork model/tokenizer revisions, two original prompts, 910 exact texts, 20 pilot IDs, batch2, tolerances, source-only calibration and evaluation protocol. No labels or downstream accuracy selected this numerical correction.

The original BF16 pilot's batch-parity failure and all debug controls remain in `artifacts/reward_model_outcome_scoring_v1/`. V2 inputs and runs are separately versioned under `artifacts/reward_model_outcome_scoring_v2/`. The environment/lock is unchanged; `configs/scoring_v1.json` and YAML retain their filenames within this new package but explicitly declare scientific_version2.0 and `bfloat16_weights_fp32_activations`. Score receipt/cache contracts include the math version, so no v1 values are reused.

The user authorized both-model pilot, then full scoring/analyses only if both pass, under the same $20 total cap. Prior attempts reserve$1 conservatively; new compute window2h at at most$1/h, shared storage/request allowance$12, no new budget inferred. The user is the infrastructure maintainer and approved both pinned checkpoint additions and permanent results storage. The API key stays in local .env/controller; no secret goes to a Pod.

Deployment uses the tested operators in `reward_model_baselines/operations/`, specifically `full_fp32_v2_worker.py` and `bootstrap_fp32_v2.py`. The external controller enforces the absolute deadline; completion monitoring verifies a permanent archive and independent local reload before Pod deletion. Work/environment/ledgers stay on local POSIX scratch; immutable checkpoint files and result archives go to `spar-super-lab-workspace` under `/workspace`.

Execution order: verify seals/software/GPU, stage exact checkpoints, pilot each RM × both framings, seal both passes, score all910 per model/framing reusing only v2 pilot receipts, seal complete3640 logical rows, durable archive/reload/shutdown, local source-only fits, seal parameters/framing/all forecasts, evaluate labels, produce report/three figures. Failed pilots/uncertain forwards stop advancement, without relaxing tolerances. No preference collection or task experiment.

Local commands use the pinned v1 Pixi interpreter or a locked v2 installation:

```bash
python -m pytest reward_model_baselines_fp32_v2/tests -q
python -m reward_model_baselines_fp32_v2 verify
python -m reward_model_baselines_fp32_v2 fit --run <new-run-directory>
python -m reward_model_baselines_fp32_v2 evaluate --run <new-run-directory>
python -m reward_model_baselines_fp32_v2 report --run <new-run-directory>
```

Never overwrite the original fitted models, predictions, outcomes, taxonomies or negative results. These RM baselines remain exploratory on the already-exposed factorial bank; success does not identify Luna's internal reward mechanism.
