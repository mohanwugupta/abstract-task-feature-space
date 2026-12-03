Inference-only recovery of the full ModernBERT study.

The original completed selection and final fits, failed validation log, and
40.56GB of sealed artifacts remain unchanged in full_live_v1 and the original
Global result tree. Recovery uses a new directory. No fit is repeated, no
weights or model choices change, no labels are used to develop this correction.

The validation bug compared full-population independent predictions to a
20-pair subset with different sorted unique IDs and microbatch/padding shapes.
The validation-only overlay in validation_patch.py compares FULL swapped input
populations, retaining the exact original production infer() calls and 1e-5
threshold. It additionally measures the old subset error for every checkpoint.
A synthetic shape-sensitive regression fails under the archived implementation;
corrected tests include actual tiny ModernBERT and a deliberate antisymmetry
violation that must still fail. Actual trained GPU diagnostics are saved before
any evaluation targets are opened. No utility information informed the patch.

The base scientific package and its recorded hashes remain frozen. The external
overlay is explicitly identified by RECOVERY_VALIDATION_PATCH.json, its source
hash, RECOVERY_SWAP_AUDIT.json and RECOVERY_PROVENANCE_SEAL.json, binding the
original training seals to the corrected prediction seal. The normal code
hashes describe the ORIGINAL package; they alone do not describe this overlay.

One cheapest available sufficient NVIDIA GPU at <=$0.80/hour,2.5h absolute Pod window and2h science cutoff. Prior
cost reserve$3 + compute ceiling$2 + disk/storage/request allowance$15 = total
cap$20. Existing estimated GPU/disk expenditure~$1.86 is included. No additional
checkpoints are downloaded. Keys stay in the controller environment; watchdog,
owned-only shutdown and pinned SSH host checking reuse tested operators.

All original checkpoints are restored from approved Global storage and SHA
verified. Local recovery checkpoint files use hardlinks to the independent
backup to avoid duplicating40GB. New outputs are saved in a separate Global
recovery_<pod>/run tree. Each backup-index entry explicitly records global_path:
inherited files point to the original permanent tree; new files point to the
new permanent tree. Both trees plus this index are the complete recovery export.
Do not delete the original tree. New outputs are independently copied/verified
on this controller before termination. Evaluation/report remain the original
frozen implementations and occur only after all14,800 predictions and recovery
provenance are sealed. Only freeze/evaluate/report/verify may execute.

First recovery dispatch was rejected by RunPod (HTTP400); A5000 catalog
availability NONE. No Pod was created and shutdown/account check confirmed no
owned resources. The next separately versioned attempt uses the cheapest
available sufficient GPU, preserving BF16 and frozen weights. GPU hardware
difference is recorded as an execution deviation, never a model-search choice.
