# Live pilot scratchpad — 2026-12-01

User authorized $20 total, supplied RUNPOD_API_KEY through .env, explicitly approved both checkpoint additions as infrastructure maintainer, requested permanent storage, and then requested safeguards plus pilot execution. Scope remained pilot only. The secret was read locally and never logged, committed, or sent to a GPU Pod.

Implemented a detached, sleep-inhibited exact-name/ID deadline controller, a separate completion/persistence monitor, documented Global Volume mounting via API v2, checksum-verified Pixi/image/bundle setup, local POSIX scratch with immutable shared checkpoints/archives, and six operational tests. Scientific modules/configurations, prompts, tokenizers, outcome texts, model SHAs, BF16 dtype, batch size 2 and numerical tolerances were unchanged. All new operators live below operations/ so frozen preflight scientific file hashes remain valid.

Attempt pilot_live_v1: Pod y95yve43rtmde3, $0.57/hour, actual RTX PRO 4000 Blackwell 24GB. Locked environment, source/code seals, nine CPU interface tests and real GPU BF16 checks passed. Download failed before scoring because the base image inherited HF_HUB_ENABLE_HF_TRANSFER=1 but the locked environment lacks optional hf_transfer. Preserve bootstrap/API setup failures too. Failure archive was written to the existing Global Volume, reloaded/hash-verified locally, and Pod deletion was confirmed. Approximately $0.0815 GPU+disk estimated, not invoiced; conservatively reserve $0.20 under the same $20 cap.

Attempt pilot_live_v2: Pod s6s12ohdeq9dp8, same rate/image digest/hardware. Disable inherited HF transfer accelerator, keeping lock/scientific config unchanged. Download and verify exact Llama checkpoint; copy/readback-verify all 12 files to approved shared SHA-specific pool path. Run 20 original source outcomes under P_neutral and P_value: 40 canonical values + 80 quality-check values = 120 scalars. All finite; repeated singles identical. Neutral batch check PASS. Value batch check FAIL: 2/20 outside absolute0.125 + relative0.01 tolerance, max difference0.296875, largest tolerance ratio2.0042. Preserve FAIL. Qwen download/pilot, full910 scoring and source fitting NOT RUN. Do not reinterpret the failure as utility evidence.

Both Pods were terminated immediately after archived results were read back/hash-verified in permanent storage and independently reloaded locally. Final account read confirms no remaining matching Pod. Estimated combined GPU+container costs $0.1579, excluding ongoing checkpoint storage/request charges; this is not an invoice. User's total cap was $20; retry cap19.8 preserves prior0.2 reserve, with12 storage/request allowance. Long-term retained checkpoint charges continue under maintainer responsibility.

Permanent final archive:
/workspace/results/reward_model_outcome_scoring_v1/pilot_live_v1_s6s12ohdeq9dp8/pilot_controller_final.tar.gz
SHA256 b9e2a1f43d747880e76d4ee9bb065750d4c2cd3f3b1613d42580d0a3b28e1843

Local researcher report, numerical audit, raw receipt replay, accounting and shutdown receipts:
artifacts/reward_model_outcome_scoring_v1/pilot_live_v2/
All120 values/input hashes replay exactly; failure has no passing pilot seal or full-score seal. The upstream registry snapshot remains preserved; maintainer approval and existing proposal do not constitute a silently edited historical registry. Only Llama is now installed; Qwen remains outstanding.

Stop at the declared numerical gate. A separately documented scoring revision could adopt batch size one throughout with a revised validation plan or investigate more stable arithmetic, then test both models. Do not widen the observed tolerance, erase the failure, silently retry unknown forwards, choose a remedy using preference labels, or begin full scoring based on this partial pilot.
