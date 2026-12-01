# RunPod execution guide — future authorized stage only

**Nothing in this guide was executed against a RunPod account.** No paid GPU or model download is authorized yet. The [pinned lab guide](https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/tree/4cde20faec336b8613aa6de2177a6272f7619f25) controls shared-pool management; copies of all 13 required docs/configs are in `infra_snapshot/`. The research pipeline is a local sequence-classifier job, not a vLLM chat service.

## Before a billable Pod

Obtain a new explicit **total** budget, allowed GPU rate, absolute billing deadline, storage/retention liability, researcher license approval and maintainer approval for the pinned checkpoints. Supply the shared `RUNPOD_API_KEY` as a secure controller environment secret; never echo it, put it on a command line or include it in a manifest. HF credentials, if needed by the maintainer, must be personal fine-grained secrets. Neither credential's presence is scientific execution approval.

Using the lab's current CLI, run these read-only checks once access is supplied:

```bash
runpodctl version
runpodctl doctor
runpodctl gpu list
runpodctl datacenter list
runpodctl network-volume list
runpodctl template search pytorch --type official
runpodctl pod list --all
runpodctl pod create --help
```

Record CLI version, volume ID for `spar-super-lab-workspace`, its data center, live rate/availability, selected template **and resolved container image digest**, host RAM (recommend 64 GB), one BF16-capable 24 GB GPU, 100 GB container disk, and how an independent controller will stop/delete the Pod by the deadline. The process timeout is **not a billing stop**. Test the watchdog mechanism before launch, and monitor it externally even if SSH/scoring fails. Do not start a Pod just to discover missing model approvals. Prefer maintainer model-pool inventory through an existing approved shared environment. No new network volume is needed.

The public pricing estimate is in `COST_ESTIMATE.json`: 2 h compute ~$0.54–$1.78; about $2.80 for a new 40 GB standard network-storage allowance over 30 days; disk plus 20% reserve gives ~$5.53. This is not an account quote or an approved cap. The volume's actual tier and incremental billing must be confirmed. Existing allocated capacity may make incremental storage zero, but do not assume this. Prior project budgets do not apply. Escalate to 48 GB only after documented 24 GB OOM, first lowering batch size; never change backend/prompts based on accuracy. A batch-size amendment must be versioned and pass a new pilot. The runner's frozen batch size is 2.

Only **after** those approvals, substitute the reviewed identifiers below. The official [CLI create reference](https://github.com/runpod/runpodctl/blob/main/docs/runpodctl_pod_create.md) was checked on 2026-12-01; recheck installed-version help. This command creates paid infrastructure and is shown for future use, not called by any package task:

```bash
runpodctl pod create \
  --name mohan-pref-rm-scores \
  --template-id "$RM_APPROVED_TEMPLATE_ID" \
  --gpu-id "$RM_APPROVED_GPU_ID" --gpu-count 1 \
  --network-volume-id "$RM_APPROVED_VOLUME_ID" \
  --volume-mount-path /workspace --container-disk-in-gb 100 \
  --min-cuda-version 12.8 --ports 22/tcp --wait-timeout 10m --wait
runpodctl pod get "$RM_POD_ID"
runpodctl ssh info "$RM_POD_ID"
```

The approved volume constrains data-center placement. The command has no hidden maximum-price guarantee: inspect the actual rate, and immediately stop/delete on a mismatch. A CLI `--wait` timeout leaves the Pod alive; use its returned ID and the independent watchdog. Install/supply Pixi 0.85.0 with official checksum verification. Capture all future Pod creation/start/stop receipts without secret fields.

## Pod setup and shared-pool checks

Clone both repos under `/root/projects`; check out the reviewed research branch/commit and the approved infrastructure registry revision. The reviewed infra SHA was `4cde20faec336b8613aa6de2177a6272f7619f25`; a future approved registry addition will have a **new** SHA, recorded separately. Do not silently change the source study.

```bash
mkdir -p /root/projects /root/scratch/hf
export SPAR_SCRATCH=/root/scratch
export HF_HOME=/root/scratch/hf
export CUDA_VISIBLE_DEVICES=0
test -d /workspace/hot-cache/models
cd /root/projects/SPAR-Super-Lab-Infra
pixi run --locked model-list
pixi run --locked model-check skywork_v2_llama8b
pixi run --locked model-check skywork_v2_qwen8b
```

Those model checks will fail until a maintainer adds the approved entries. Do not substitute the registered base instruction models or run an independent shared download. Optional `pixi run --locked model-stage <id>` is only for measured pool-I/O bottlenecks, with approved local staging paths; do not stage by default. The scoring adapter verifies every checkpoint shard SHA256 and the pinned checkpoint-index Git blob before loading. CPU libraries are installed in the new project Pixi environment; old environments are untouched.

The public clone does not contain all later scientific assets. Transfer the checksum-verified **prepared input/code bundle** to the research checkout, preserving its relative paths. It contains ordinary data exports and public tokenizers, never RM weights, environments or secrets. Verify the bundle manifest locally before extraction, and then:

```bash
cd /root/projects/abstract-task-feature-space/reward_model_baselines
pixi install --locked
pixi run --locked python -m reward_model_baselines verify --without-originals
pixi run --locked test
nvidia-smi
pixi run --locked python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count(), torch.cuda.is_bf16_supported())'
```

`--without-originals` explicitly reports that raw local historical files were not rehashed on this host; the prepared exports and seals still must pass. The complete raw-source recheck was done locally. Rerunning the initial source export on an incomplete public clone is not allowed. This environment pins Torch 2.8.0 / Transformers 4.56.1 / CUDA 12.8 dependencies; the image digest/driver remain a pending live compatibility check.

## Approval record, pilot, full scoring

Create a **reviewed, non-secret** runtime authorization JSON outside Git from `configs/authorization.example.json`. Enter the user approval reference; scopes `pilot` (then separately `full` if authorized); both target IDs; maintainer and license decisions; approved shared paths; Pod ID; actual GPU rate; compute/total caps and non-compute maximum liability; actual Pod start timestamp; a fixed absolute UTC billing deadline; and independently verified autostop. Do not set booleans just to silence a gate. Authorized time is cumulative across processes/models/restarts; it never resets from process start. Save the authorization receipt and invoice for accounting, without credentials. Approval for checkpoint placement/downloading is a separate maintainer step, never implied by this JSON.

```bash
export RM_AUTH=/root/scratch/rm_authorization.json
export RM_RUN=../artifacts/reward_model_outcome_scoring_v1/live_v1
export RM_LLAMA=/workspace/hot-cache/models/Skywork--Skywork-Reward-V2-Llama-3.1-8B--cba2f842f3f1af2f1b2f0d35e794d789976390c5
export RM_QWEN=/workspace/hot-cache/models/Skywork--Skywork-Reward-V2-Qwen3-8B--6f19fdefb933293d4898bdb59a96f7223d998659
pixi run --locked pilot --run "$RM_RUN" --model skywork_v2_llama8b --checkpoint "$RM_LLAMA" --authorization "$RM_AUTH"
pixi run --locked pilot --run "$RM_RUN" --model skywork_v2_qwen8b --checkpoint "$RM_QWEN" --authorization "$RM_AUTH"
```

Pilot: 20 fixed source outcomes × two framings × two models = 80 canonical scores, plus repeat and batch checks (240 scalar checks total). The first passes are cached. Inspect both model `PILOT_REPORT.json`s for finite/spread/parity/no-OOM checks, all receipts, token hashes, peak memory, actual timing and launch metadata. Repeat tolerance 1e-5 absolute/relative; BF16 batch tolerance 0.125 absolute + 0.01 relative, predeclared before GPU scores. Tolerance is numerical, not evidence of semantic validity. Re-estimate full runtime from measured throughput and remaining deadline; do not run full without enough approved liability. Both pilots must pass; no real GPU pilot has passed yet.

```bash
pixi run --locked score --run "$RM_RUN" --model skywork_v2_llama8b --checkpoint "$RM_LLAMA" --authorization "$RM_AUTH"
pixi run --locked score --run "$RM_RUN" --model skywork_v2_qwen8b --checkpoint "$RM_QWEN" --authorization "$RM_AUTH"
```

Run models sequentially. Full scoring reuses pilot receipts, yielding 910 scores per model/framing, 3,640 total. Every run is bound to code/config/tokenizer/model/roster hashes, and runtime package versions must match the Pixi pins. Resume with the identical command and same run directory on the same Pod; completed forwards are skipped. A different Pod requires a newly registered run and pilot, preserving previous receipts. Failed or dispatched-without-completion attempts stop execution. Review failures explicitly and register a separately versioned retry, keeping originals. Do not delete started/failed files or mix new settings into an existing run. Interrupted pilot without a completed report also stops rather than silently repeating validation. Deadlines can stop a process but only the external watchdog can stop billing.

## Durable sync, cleanup, then local analysis

Before deleting any Pod, copy the entire immutable live run (including launches, quality checks, started/failed/completed receipts, reports and authorization hash) to a local research archive. Export safe account start/stop/invoice metadata separately, including storage/retention charges. Check all 3,640 logical IDs/hashes and reload the remote copy; a command's success alone is insufficient. Use the lab's branch/PR workflow for code/config and ordinary result tables; use an approved private HF dataset only for genuinely large unpublished artifacts. Do not commit checkpoint weights or environment caches. The current bundle is **local, not yet remotely backed up**.

Example with reviewed SSH details and existing GitHub authentication (no secrets in commands):

```bash
rsync -a --checksum -e "ssh -p $RM_SSH_PORT" "root@$RM_SSH_HOST:/root/projects/abstract-task-feature-space/artifacts/reward_model_outcome_scoring_v1/live_v1/" artifacts/reward_model_outcome_scoring_v1/live_v1/
```

Create a durable tar/hash manifest of the reloaded live run and persist through the approved GitHub branch/PR (or approved private HF path), reload into a fresh directory and verify hashes. Publish selected ordinary outputs using explicit paths; never `git add .` in this working tree. Raw full-run ledger remains in the durable archive. Local scratch or shared hot cache alone is not a durable backup. Record the actual remote URI/commit/digest before marking sync complete.

```bash
runpodctl pod stop "$RM_POD_ID"
runpodctl pod delete "$RM_POD_ID"
runpodctl pod list
```

Verify termination with the account; don't delete shared checkpoints or volumes. Storage retention/cleanup is the maintainer's agreed action and may continue billing after Pod deletion. Reconcile start-to-stop compute (including setup/download/load/sync), disk, storage and actual invoice against the total cap. If output sync fails close to the hard deadline, the independent cap takes precedence: preserve whatever receipts can be durably saved and report failure.

From the complete **local** research checkout:

```bash
cd reward_model_baselines
pixi run --locked fit --run ../artifacts/reward_model_outcome_scoring_v1/live_v1
pixi run --locked evaluate --run ../artifacts/reward_model_outcome_scoring_v1/live_v1
pixi run --locked python -m reward_model_baselines report --run ../artifacts/reward_model_outcome_scoring_v1/live_v1
pixi run --locked verify
```

The fitter opens source training labels only; it freezes 96 reward/control calibrations (edge + five category folds), framing selections and all item forecasts before `evaluate` opens test labels. Evaluation preserves equal-order factorial averaging, source orientation weights, exact folds, all failures and fixed-fit cluster CIs. `report` emits all tables, three figures, paper summary and a researcher handoff. It cannot run on the empty preflight. A later scientific or code amendment requires a new version and disclosure, not overwriting frozen outputs or selecting by factorial accuracy.
