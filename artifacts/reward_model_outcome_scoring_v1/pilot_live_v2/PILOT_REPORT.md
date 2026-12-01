# Live reward-model pilot — stopped at failed numerical gate

The shutdown safeguards were implemented and exercised. Both created Pods are confirmed terminated; other researchers' Pods were untouched. The 20-outcome Llama pilot ran under both frozen prompt framings, but **the pilot did not pass**. Qwen and full 910-outcome scoring were not run, and no preference fitting or new preference collection occurred.

| Framing | Largest repeated-single difference | Largest single/batch difference | Outside declared batch tolerance | Status |
| --- | ---: | ---: | ---: | --- |
| P_neutral | 0.000000 | 0.250000 | 0/20 | PASS |
| P_value | 0.000000 | 0.296875 | 2/20 | FAIL |

All 40 canonical Llama scores were finite and nonconstant. Repeated batch-size-one scores were identical. Of the 20 value-framing comparisons, two exceeded the predeclared rule `abs(batch - single) <= 0.125 + 0.01 * abs(single)`; the largest violation was 2.004 times its allowed tolerance. The neutral framing passed that combined absolute/relative rule despite a 0.25 maximum absolute difference. The value-framing maximum absolute difference was 0.296875. No tolerance, precision, backend, prompt or outcome was changed to obtain a pass.

Planned coverage was 80 logical scores across two models/two framings. Collected: 40 canonical scores and 120 scalar pilot checks for Llama; Qwen: 0. The first model's failed gate stops advancement, so there is no complete two-model pilot or full-run authorization receipt. The numerical check took 29.75 seconds after loading; peak allocated GPU memory was 15.056 GB. There was no scoring OOM or truncation. Hardware: one RTX PRO 4000 Blackwell 24GB, Torch 2.8.0 BF16/eager, frozen batch size 2, exact pinned Llama revision and original chat template. Nine Linux interface tests and actual GPU BF16 checks passed before downloading/scoring.

## Preservation and permanent storage

Volume: `spar-super-lab-workspace`. The full final archive is at:

`/workspace/results/reward_model_outcome_scoring_v1/pilot_live_v1_s6s12ohdeq9dp8/pilot_controller_final.tar.gz`

SHA256: `b9e2a1f43d747880e76d4ee9bb065750d4c2cd3f3b1613d42580d0a3b28e1843`. The copied archive was read back and hash-verified on the Global Volume, downloaded again, independently hash-verified locally and extracted under `reloaded/`. It contains the failed pilot report, all canonical/quality receipts and raw scores, exact runtime/configuration records, download/storage checks and failure logs. The permanent parent directory also contains the setup/failure archives and verification receipts. The earlier setup-only attempt remains in `pilot_live_v1_y95yve43rtmde3` on that volume. No scientific artifact was overwritten.

The complete Llama checkpoint is installed at `/workspace/hot-cache/models/Skywork--Skywork-Reward-V2-Llama-3.1-8B--cba2f842f3f1af2f1b2f0d35e794d789976390c5`; all 12 files were copied and read-back SHA256 verified. Total installed bytes: 15027201298. Qwen checkpoint placement remains outstanding. The pinned infrastructure registry originally lacked these models; maintainer approval is recorded, with the upstream registry proposal preserved rather than silently editing its historical snapshot.

## Implementation and costs

A separate local controller, outside the Pod/scoring process, enforces a fixed two-hour deadline and keeps the local computer awake. It can terminate only the exact unique run name/ID. A separate completion monitor persists and verifies receipts before immediate termination on success or failure. It was exercised twice in real runs. The Runpod key stayed on the local controller and was never sent to the GPU Pod. Six operational tests pass, including ownership isolation, budget limits, API argument segmentation and disabling an inherited optional HF transfer accelerator.

The first attempt failed before scoring because the image enabled an uninstalled optional `hf_transfer` library. Its evidence is preserved. The versioned retry disabled that image setting without changing the locked dependencies or scientific scoring contract. Earlier API-argument/setup-script failures are likewise preserved; none dispatched model scoring.

Estimated combined GPU + container-disk charge for both attempts: **$0.1579**, based on observed lifecycle and $0.57/hour, not an invoice. Additional usage-based persistent checkpoint storage and request charges remain separate; the $20 total cap and conservative storage allowance are recorded in COST_ACCOUNTING.json. Retained shared checkpoints continue accruing storage charges until the maintainer changes retention.

## Next step

Do not launch full scoring using this failed batch-size-two pilot. The evidence supports deterministic single-item scoring on this tested configuration. A documented new scoring version could use batch size one throughout, with an explicitly revised numerical validation plan and both-model pilot; alternatively investigate a stricter numerical implementation. Preserve this failure and do not widen tolerances after observing it. No preference labels or downstream accuracy should choose the remedy. Qwen's real-model pilot and complete coverage remain untested.
