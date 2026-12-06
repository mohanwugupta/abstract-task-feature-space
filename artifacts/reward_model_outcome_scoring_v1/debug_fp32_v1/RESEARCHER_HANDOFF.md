# Debugging the failed reward-model pilot

**Cause established for this model/hardware/configuration:** batch-shape-dependent low-precision transformer computation, rather than corrupted text, incorrect padding/pooling, nondeterministic repeated calls or a final-score export bug. Full FP32 activations/compute eliminate the failed gate on the tested 20 outcomes, using the same stored checkpoint weights. This is a numerical diagnosis, not evidence about Luna's preferences or utility predictiveness.

## What failed

Llama value framing gave the same outcome score 2.3125 when run alone and 2.609375 when batched. A second case changed from 1.5078125 to 1.75. The safety gate required abs(single-batch) <= 0.125 + 0.01*abs(batch), and both exceeded it. Repeated single-input calls were identical. All scores were finite, inputs were untruncated, and checkpoint hashes passed. The original FAIL remains preserved; Qwen and full910 scoring remain unrun.

## Tests that locate the error

- All original 40 single scores and 40 batched scores reproduced exactly on a fresh Pod. The problem is reproducible batch dependence, not random run-to-run drift.
- Offline reconstruction found correct padding masks, identical unmasked token IDs and the same final real token for all40 inputs. Both failing cases were the longer member of their pair, with no padding: source:100 had47 tokens versus42; source:484 had48 versus46.
- Duplicating an input into a two-item batch, without any padding, still produced up to0.296875 drift and three value-framing tolerance failures. Cross-input semantics and shifted padding positions cannot explain that result.
- Changing padding side or specifying explicit token positions did not remove the failure.
- Hidden representations before the scoring head differed. Recomputing the final head in FP32 on the captured states still produced a0.300194 score difference in the duplicate-input control; final BF16 logit export/rounding alone is not the explanation.
- Disabling BF16 reduced-precision reductions, FP32 linear operations alone, FP32 attention alone, and both partial changes all left some failures. Negative controls are retained in ALL_DIAGNOSTIC_COMPARISONS.csv; no tolerances were widened.

The relevant mechanism is finite-precision computation inside the transformer. Batched kernels and intermediate BF16 rounding yield different internal states as tensor shapes change. These controls isolate that category of cause; they do not identify one particular CUDA instruction or claim a PyTorch correctness bug. [PyTorch's numerical-accuracy documentation](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html) explains that batched and slice computations need not be bitwise identical and discusses BF16 reduction precision.

## Effective numerical correction

Keep checkpoint parameters in their original BF16 storage, promote embedding outputs/activations to FP32, and perform linear operations using temporary FP32 casts of their existing weights. This keeps activations, normalization, rotary arithmetic, attention, residuals and the output head in FP32. Only one layer's cast weights need temporary memory, so it fits the existing24GB GPU. There is no fine-tuning or change to the stored parameter values.

| Configuration | Neutral max single/batch gap | Value max single/batch gap | Value failures/20 |
| --- | ---: | ---: | ---: |
| Original BF16 |0.250000|0.296875|2|
| FP32 activations throughout |0.000032425|0.000023484|0|

With duplicate, unpadded inputs, the FP32 maxima were0.000032425/0.000020981 for neutral/value. Repeated singles remained exactly identical for both framings. All four FP32 comparisons passed the original tolerance. The maximum value-framing paired gap is roughly12,600 times smaller. The runtime parameter-version checks confirm no parameter updates. Tiny real Llama and Qwen3 CPU tests independently compare the candidate arithmetic to a genuine full `.float()` reference and verify unchanged parameter values/dtypes plus restoration of methods after exceptions. Eleven operational/numerical tests pass (RED/GREEN logs retained).

Candidate implementation: reward_model_baselines/operations/numerical_precision.py (`fp32_activations` context manager). It is explicitly opt-in and is NOT silently enabled in the original frozen adapter. The actual GPU diagnostic uses the same embedding-promotion/FP32-linear method. Different arithmetic can shift absolute scores, so a new scoring version must generate all of its own scores consistently; do not mix these diagnostic values into the old pilot or a prospective forecast seal.

## Reporting correction

The earlier narrative audit used abs(single) to scale the relative tolerance; NumPy's actual call used abs(batch). The corrected offline audit reproduces the actual gate. Both conventions flag exactly the same two original cases, so this reporting discrepancy did not cause the failure. Also, relative tolerance depends on absolute score level, so neutral passing and value failing does not show that only the value prompt has numerical drift.

## Preservation, spend and shutdown

Both debug jobs and both prior pilot attempts are confirmed terminated; no other lab Pods were modified. The key stayed on the local controller. Existing checkpoint storage was reused read-only, with no new model downloads or new outcomes. No preferences were collected, no utility labels entered this diagnosis, and no preference model was fitted or retuned.

Permanent full-FP32 archive:
`/workspace/results/reward_model_outcome_scoring_v1/pilot_live_v1_oh30i8tm1hw4zg/pilot_controller_final.tar.gz`
SHA256 `4b91a5f158133c6816927bbec3eed34b7596b37338d817adaa8dd5b78552018a`.

Permanent preceding control-grid archive:
`/workspace/results/reward_model_outcome_scoring_v1/pilot_live_v1_dls9yq17wjmi3j/pilot_controller_final.tar.gz`
SHA256 `aec2b2a7e7116167a023530f53ab4e71de5678ea927b41346a618392c68f732b`.

Both were read-back verified on the Global Volume and downloaded/hash-verified independently locally before Pod deletion. Local reloaded data, exact code/configuration, raw diagnostic vectors and comparison tables are alongside this report. The original failed pilot and all ineffective controls remain preserved.

Estimated total GPU plus container-disk cost across all four attempts: **$0.3212**. This is an observed-lifecycle estimate, not a provider invoice; retained checkpoint storage and request charges are additional. The original $20 total cap remains in effect. Debug setup also exposed API rate limiting: bounded429 backoff and larger idempotent transfer chunks were added; uncertain timed-out mutations are never automatically retried. This infrastructure issue is separate from the numerical root cause.

## Decision and remaining work

The original BF16/batch2 pipeline should not advance. A new version can adopt BF16 weight storage with FP32 activation arithmetic, then rerun the prescribed both-model pilot, preserving the original failed version. Qwen's actual reward checkpoint is still untested. These results validate a candidate correction on one model, one hardware/software configuration and20 existing outcomes, not universal batch invariance or utility prediction. No full scoring has been launched and no production/frozen scientific configuration was altered by debugging.
