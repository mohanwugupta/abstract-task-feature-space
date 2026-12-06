# Luna: joint pair encoding versus independent scoring

Status: **both real GPU smoke tests passed**; the full20+6-fit experiment awaits a separate budget and long-run coordination. See `artifacts/luna_pairwise_cross_encoder_v1/smoke_live_v1/RESEARCHER_HANDOFF.md`. The original offline preflight is preserved below. The completed Skywork reward-model study and its budget are separate.

Both predictors use `answerdotai/ModernBERT-base`, model/tokenizer commit `8949b909ec900327062f0ebf497f51aef5e6f0c8`. Independent scoring subtracts two separately encoded outcome values. Joint scoring uses the native tokenizer pair API and `0.5 * (g(A,B) - g(B,A))`. Both use the first CLS representation, a paired-seed scalar head without bias, full encoder training, and one display-order parameter supported by independently reconstructed raw source responses. No generated utilities, reward-model targets, outcome/category embeddings, new preferences, or factorial-based selection.

New outputs: `artifacts/luna_pairwise_cross_encoder_v1/<run_id>/`. Prepared inputs are at `preflight_v2/`. Original inputs/results remain read-only. `analysis_plan.lock.json` fixes the two architectures, five category folds, two learning rates, epochs 1–3, and final seeds `[20261202,20261203,20261204]`. Exactly 20 selection fits and six final fits; no search expansion.

## Offline commands

From the repository root:

```bash
pixi install --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml cross-data-audit
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml cross-test
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml python -m luna_pairwise_cross_encoder preflight
pixi run --locked --manifest-path luna_pairwise_cross_encoder/pixi.toml cross-verify --originals
```

The isolated environment pins Python 3.11.8, Torch 2.8.0 and Transformers 4.56.1. The Pixi lock was installed successfully without changing historical environments. Tests use random tiny ModernBERT models and explicitly synthetic data; all generated fixture figures remain in temporary test directories and carry a synthetic watermark. No pretrained model weights are needed for these commands.

`cross-test` creates a fresh code-bound test attestation; source changes afterwards invalidate preflight. Already verified attestations can be checked without rerunning. If changes are needed after freezing, preserve the existing directory and use a new version, rather than replacing scientific outputs.

## Authorized RunPod stages

Follow [RUNPOD_GUIDE.md](RUNPOD_GUIDE.md). The CLI never provisions a Pod or downloads a checkpoint. Production training requires a verified local checkpoint, a current Pod-bound authorization, an independent shutdown controller, and a fresh preflight seal.

```bash
python -m luna_pairwise_cross_encoder smoke --run <run> --snapshot <verified-snapshot> --authorization <smoke-approval.json>
# Stop here; approve the measured full-run budget separately.
python -m luna_pairwise_cross_encoder select --run <run> --snapshot <verified-snapshot> --authorization <full-approval.json>
python -m luna_pairwise_cross_encoder final-fit --run <run> --snapshot <verified-snapshot> --authorization <full-approval.json>
python -m luna_pairwise_cross_encoder freeze --run <run> --snapshot <verified-snapshot> --authorization <full-approval.json>
python -m luna_pairwise_cross_encoder evaluate --run <run>
python -m luna_pairwise_cross_encoder report --run <run>
python -m luna_pairwise_cross_encoder verify --run <run>
```

All scientific CLI stages disable network connections. At most one active GPU, with paired architectures run sequentially. Optional `--microbatch {1,2,4,8,16}` is a frozen engineering setting per run; effective batch remains 16 edges. Default microbatch is four. Optimizer loss uses `number_of_training_edges / (batch_edges * total_valid_judgments)` times the summed microbatch judgment NLL, an unbiased uniform-edge sampling estimate of the global judgment-normalized objective. The two actual orientation cells stay grouped within each edge. Gradients are clipped at 1.0; matrix weight decay is 0.01, with gamma/norm/bias excluded equally for both architectures.

## Separation and metrics

`training/` contains only source outcomes, observed training counts and original category splits. `identity/` has label-free held-out joins. `targets/` contains separate evaluation-only counts and frozen baselines. Training's file guard rejects target imports, nontraining prepared files, and the original raw target/baseline paths. It is an accidental-leakage guard, not a hostile-code sandbox. The optimizer never imports evaluation code. The source audit already knows historical labels/results, so this is training isolation, not researcher blindness.

Selection pools judgment-weighted losses over the original training edges touching held-out categories; an edge connecting different held-out folds may appear in both validation folds. The reserved 1,000 responses never select hyperparameters. Their historical owner mapping yields one category-held-out forecast per pair, including 203 both-unseen comparisons. Three final fits per architecture generate individual-seed and equal **probability-average** forecasts; never an average of logits or an ensemble of architectures.

Primary: tradeoff conditional log loss, cross minus independent, weighted by actual valid judgments. Intervals use the original 10,000 paired, domain-stratified family draws, recomputing each resampled numerator/denominator ratio. Seed standard deviations are reported separately. R0/R1/R2 are harmonized from their actual oriented probabilities on the same judgments. Historical marginal R1 loss 0.9191665501 remains separately preserved. All factorial findings remain exploratory on an already-exposed bank.

## Checkpoints and recovery

Every epoch's weights, validation predictions and metrics are immutable and hash-sealed. Completed fits are verified/reused. Optimizer/scheduler/RNG scratch supports recovery only at verified epoch boundaries. Incomplete epoch directories or uncertain resume boundaries stop with their evidence intact; use a documented new attempt rather than silently overwriting or treating a partial model as complete.

The worst-case schedule retains 60 CV plus 18 final epoch checkpoints, about 47 GB before optimizer scratch. Large files are Git-ignored. Before deleting a Pod, preserve the checkpoints in an approved private HF location or an independent controller backup **in addition to** the Global Volume. `python -m luna_pairwise_cross_encoder.durability manifest --run <run>` creates the complete hash manifest. `verify-copy` independently hashes a controller-side copy; it refuses to run as a disposable-Pod backup. The preflight and handoff give the current unexecuted gates and spending request.

### Validation-only recovery after the full training run

All20 source-selection fits and6 final fits completed in `full_live_v1`.
Prediction validation stopped because the swap check used only20 reversed pairs,
which changed the independent scorer's sorted unique-outcome microbatches and
BF16 padding shapes relative to the full prediction population. Preserve that
run and its failure receipts. Do not retrain or loosen the1e-5 tolerance.

`runpod_cross_recovery_v1/validation_patch.py` is an explicit, tested external
validation-only overlay. It retains the exact frozen production `infer()` calls
and compares the full swapped population. The base package and its historical
hashes remain unchanged. The overlay's source hash, old-versus-corrected swap
errors, and prediction/training seals are bound separately by
`RECOVERY_PROVENANCE_SEAL.json`; the old code hashes alone do not describe the
effective recovery procedure. See `runpod_cross_recovery_v1/README.md` for the
RED/GREEN regression, actual ModernBERT checks, budget and durability controls.
The successful recovery outputs belong in their own versioned run directory.

The full execution is now complete. Final versioned results, three figures,
independent verification, costs and shutdown receipts are linked from
`artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/COMPLETION.md`.
The source-only selection and all trained weights remain frozen. The primary
exploratory contrast provides no clear cross-encoder advantage; no additional
search or preference collection was performed. A separately sealed formatting
patch fixes a duplicate architecture keyword in report assembly. Read the
export clarification: transient optimizer/RNG resume states are not retained,
while all immutable epoch weights/configurations and inference artifacts are.

Post-study checkpoint retention was explicitly approved: retain the six final
ensemble members and ten selected fold models. Historical seals and all
nonweight results stay unchanged, with intentional removals recorded separately
in `artifacts/luna_pairwise_cross_encoder_v1/retention_v1/RETENTION_MANIFEST.json`.
The legacy full-weight verifier requires all68 epochs and is intentionally no
longer applicable after pruning. Use the read-only retention-aware verifier
from `runpod_cross_retention_v1/README.md` to check the16 retained weights and
all original nonweight artifacts. Restore these16 weights from permanent
storage before verifying a new Git checkout; model weights stay outside Git.
