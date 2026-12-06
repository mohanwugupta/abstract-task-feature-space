# RunPod execution and preflight

No Pod launch, checkpoint download, shared registry modification, or external checkpoint publication is performed by this guide. The user must approve new compute and this checkpoint addition. Prior Skywork approvals are not reused.

Infrastructure main was rechecked on December 2, 2026: `4cde20faec336b8613aa6de2177a6272f7619f25`. Actual quickstart, RunPod, model pool, Pixi, compute, storage and research-workflow docs are preserved under `infra_snapshot/`. The actual registry contains no ModernBERT entry. Actual mounted availability is unknown until an authorized mount check. Pool registration and installation are separate facts.

## Proposed first authorization

One real smoke Pod, at most two hours and at most $1/GPU-hour, with $1 reserved for disk/storage/requests: **$3 total proposed, not yet authorized**. Choose the cheapest currently available sufficient GPU; 24 GB is a starting candidate, not a measured requirement. Public pricing checked December 2 lists A5000 $0.27/hour, RTX3090 $0.50, RTX4090 $0.89 and A40 $0.59; these are not availability or account quotes. Validate the actual rate before dispatch. No H100/multiple GPUs. Proposed local disk 150 GB for the later full workload; smoke can use less if staging needs permit.

Request maintainer approval for the exact public Apache-2.0 ModernBERT snapshot, approximately 0.6 GB. `configs/MODEL_REGISTRY_PROPOSAL.yaml` is a proposal only. The model and tokenizer revision is `8949b909ec900327062f0ebf497f51aef5e6f0c8`; checkpoint SHA256 is `340ac08b74eef0d7bdec2d7981a6a3d4249bf0e6aab60634b72ad02c2b8023a9`. No HF token is needed to read this public checkpoint. A personal token/private repository may be needed for the later learned checkpoints, separately approved.

## Controller and model setup, after approval

1. Obtain the RunPod API key through the **external controller's secret environment**. This pipeline never reads/writes a credential file or passes the RunPod key to the Pod. Personal HF upload credentials, if needed later, are separate secrets.
2. Check available GPUs, the shared volume and account rate using the lab CLI/API. Use a unique `mohan-luna-cross-smoke-<suffix>` Pod name and one sufficient on-demand GPU. Attach Global Volume `spar-super-lab-workspace`, ID `cmubcjykw000007jkeffgf2jh`, at `/workspace`; it is not a network-volume mount. Do not access or stop another researcher's Pod.
3. Set an absolute start/deadline and reserve shutdown time. Run `python -m luna_pairwise_cross_encoder.operations.watchdog --config <nonsecret-controller.json> --out <heartbeat.json>` detached on the external controller with sleep inhibition. Verify ARMED and exact Pod/name binding before training. It attempts shutdown 90 seconds before the deadline and confirms deletion via account reads. A Python process timeout alone does not stop billing.
4. Check the mounted pool using the pinned infrastructure's `pixi run model-list` and `model-check` after the approved registry entry is available. If absent, stage the exact approved public snapshot on `/root/scratch` first, verify the model-lock metadata and checkpoint hashes, copy immutable files to the approved shared path, and verify every shared file by readback. Keep Hugging Face cache/locks and training state off the object-backed Global Volume. Never overwrite an existing mismatched snapshot. Record the mount/model checks and approved registry change rather than editing the preserved preflight registry snapshot.
5. Clone the research project under `/root/projects`; use `/root/scratch` (`SPAR_SCRATCH`) for fast work. Install this package's exact Pixi lock. The previously tested CUDA image may be used as a candidate, pinned by digest; verify the actual GPU driver, BF16 gradients, model interface and memory in this new smoke. Do not assume an 8B reward-inference configuration establishes training performance. No vLLM service is involved.
6. Transfer the immutable execution bundle, verify its SHA256, and run `cross-verify` on its prepared exports. On another host, original absolute source paths are not claimed to have been rechecked; `--originals` is only for a host with those exact raw inputs.

The nonsecret GPU authorization must contain: `authorized`, `approval_reference`, `stages`, exact `pod_id`, `started_utc`, `deadline_utc`, `max_compute_hours`, `gpu_rate_usd_hour`, `compute_cap_usd`, `non_compute_allowance_usd`, `total_cap_usd`, `checkpoint_approved`, and `independent_shutdown_verified`. Dates must be timezone-aware and the absolute window must fit the approved hours. The smoke approval grants only `stages: ["smoke"]`; it cannot authorize `select`, `final-fit`, or `freeze`. Resume cannot reset the start/deadline or spending cap. No keys belong in this JSON. Authorization receipts persist only an explicit nonsecret allowlist.

## Real smoke

```bash
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml cross-smoke \
  --run <new-local-run> --snapshot <verified-local-snapshot> \
  --authorization <smoke-approval.json> --microbatch 4
```

The source-only fixture has 20 pairs: 12 training and eight excluded-category validation pairs from frozen fold0, with long-text cases plus hash-selected cases. Both architectures must pass exact-initialization, finite gradients/logits, no truncation, antisymmetry, repeatability and weight reload checks. The code measures peak GPU allocation, training throughput and validation loss, saves all weights/receipts, and projects the full 20-fold-fit plus six-final-fit schedule. Smoke quality is an implementation check; its preference accuracy is not a selection gate.

Stop after smoke and archive/readback/checksum its results and both checkpoints to the Global Volume **and an independent durable copy**; then delete the owned Pod and verify the account. Return the measured runtime/VRAM and a new full-run spending proposal. Do not auto-advance from a $3 smoke approval.

## Full experiment, after a separate measured budget approval

Recover the verified smoke and source bundle, use the same code/plan and approved runtime configuration, then run `cross-select`, `cross-final-fit`, `cross-freeze`, `cross-evaluate`, `cross-report`, and `cross-verify`. Pass the explicit current full-run authorization and exact checkpoint to GPU stages. Selected rates/epochs are sealed after source-only validation; final checkpoint manifests and all 14,800 forecast rows are sealed before evaluation target access.

The planned upper bound is 78 scientific epoch checkpoints (60 selection, up to18 final), approximately47 GB; optimizer/RNG resume scratch is additional. Training is sequential, with both actual order cells grouped per edge and effective batch16 unchanged. Record wall-clock costs, actual GPU rate, missing/failed stages, software, seeds, optimizer schedules and checkpoint hashes. A budget shortfall stops the run; do not reduce folds/seeds or expand the model search.

Generate `SCIENTIFIC_EXPORT_MANIFEST.json`. Publish large learned checkpoints only to an approved private HF destination or copy to independent controller storage; checksum and verify that second durable copy. The Global Volume is a shared cache, not the only permanent copy of unique fits. Keep ordinary configs, seals, metrics, predictions and reports on a research Git branch/PR. Preserve all epoch weights, failed attempts and negative results; transient optimizer scratch is explicitly excluded from the canonical export. Verify backup and account shutdown before reporting completion. No automatic follow-up experiment.

Official sources: [lab infrastructure](https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/tree/4cde20faec336b8613aa6de2177a6272f7619f25), [RunPod pricing](https://www.runpod.io/pricing), [ModernBERT model card](https://huggingface.co/answerdotai/ModernBERT-base/tree/8949b909ec900327062f0ebf497f51aef5e6f0c8), [pinned Transformers ModernBERT interface](https://huggingface.co/docs/transformers/v4.56.1/en/model_doc/modernbert).
