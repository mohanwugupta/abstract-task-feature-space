# Completed reward-model study — researcher handoff

Completed December 1, 2026 (America/New_York). Both real 20-outcome pilots passed before the full run. All 910 exact outcomes were scored under both original prompts with both pinned Skywork models: **3,640/3,640 logical scores**, all finite, without truncation or failed/missing rows. No new Luna preferences, outcomes, reward-model training, or changes to historical predictions.

## Main finding

The scalar reward models do **not clearly improve on chance on the 100 predefined tradeoffs**. Source-only calibrations produce nearly 50/50 forecasts. This closes the large loss gap to the original overconfident R1 predictor, but does not demonstrate useful tradeoff prediction. No model or prompt was selected by these factorial results.

| Model / prompt | Log loss | 95% family CI | Majority accuracy |
| --- | ---: | --- | ---: |
| skywork_v2_llama8b / P_neutral | 0.6930634 | 0.6911563–0.6948813 | 53.76% |
| skywork_v2_llama8b / P_value | 0.6940531 | 0.6889985–0.6992420 | 56.99% |
| skywork_v2_qwen8b / P_neutral | 0.6932123 | 0.6931650–0.6932622 | 44.09% |
| skywork_v2_qwen8b / P_value | 0.6915276 | 0.6894295–0.6935327 | 50.54% |


Chance log loss is 0.6931471806. The paired chance contrasts include zero for Llama-neutral, Llama-value and Qwen-value. Qwen-neutral is slightly worse than chance: loss difference +0.0000650819, 95% CI [+0.0000178377, +0.0001149996]. These are descriptive unadjusted intervals, conditional on fixed fits. All four models improve on original R1 (paired loss differences about −0.225 to −0.228, with intervals entirely below zero); none clearly improves on frozen R0. R0 loss is 0.6846598380, R1 remains 0.9191665501 and R2 is 0.7503883549. Brier scores, all contrasts, nuisance comparisons, all-600/single-axis/concordant sensitivities and counts remain in the full report and evaluation CSVs.

Tradeoff majority accuracy uses 93 non-tied comparisons; seven observed ties are excluded. The 100 tradeoffs contain 1,998 valid judgments; the full 600-pair bank contains 11,988 valid and 12 missing/uncertain scheduled responses. Bootstrap uncertainty uses all 50 families, both constructions, ten domain strata and the original 10,000 resamples, not independent-response resampling.

## Ranking, calibration and source tests

Raw reward tradeoff ranking accuracy is 53.76% / 56.99% for Llama neutral/value and 55.91% / 50.54% for Qwen neutral/value. Qwen-neutral's learned negative beta reverses its raw direction, reducing calibrated direction accuracy to 44.09%. This distinction is retained; there is no silent sign flip or arbitrary zero-shot sigmoid loss. Rank correlations of score differences with tradeoff choice rates are only 0.034, 0.020, 0.244 and 0.129 respectively.

The source-only framing-selection rule designated **P_neutral for both models**; neither inner-CV interval reliably favored P_value. Both prompts are nevertheless reported. Primary source-selected known-edge losses are Llama 0.6816032 and Qwen 0.6937883. Category-held-out primary losses are 0.6645608 and 0.6965479, with distinct 203-both-unseen losses 0.6679967 and 0.6957182. Each category calibration excludes every training edge touching its held-out categories and makes its own source-only framing choice. Do not equate these populations or select the retrospectively better value framing after inspecting evaluation.

## Method and teach-back

Each exact outcome is the assistant response to one of the two original fixed user prompts. The model returns its raw scalar sequence-classification logit, without generation, sigmoid or utility normalization. Source-only two-parameter binomial logistic regression then predicts sigmoid(beta × (reward_i − reward_j) + gamma × physical_order), with no free intercept. Regularization is selected using the frozen nested source-only folds; order precision is 0.001. Only original valid observed choices on 9,510 source edges enter these 96 new calibrations and their CV; original reward/preference models are untouched. All parameters, framing choices and item forecasts were sealed before the new evaluation process loaded reserved/factorial labels.

| Model / prompt | beta | gamma | penalty |
| --- | ---: | ---: | ---: |
| edge:skywork_v2_llama8b:P_neutral:reward | 0.022760165 | 0.093217881 | 0.01 |
| edge:skywork_v2_llama8b:P_value:reward | 0.049873566 | 0.094980540 | 0.001 |
| edge:skywork_v2_qwen8b:P_neutral:reward | -0.001649264 | 0.092943443 | 0.1 |
| edge:skywork_v2_qwen8b:P_value:reward | 0.057676101 | 0.093677227 | 0.001 |


A higher reward increases fitted preference when beta is positive and decreases it when beta is negative. Gamma captures a modest preference for the first displayed outcome. Swapping endpoints and display order complements the probability; averaging the two orders removes a net first-position advantage at equal reward. Tiny beta produces probabilities close to one half even when reward rankings differ. These source-trained models do not establish that Luna internally uses these scores or categories. Prompt changes alter rankings; the models share Skywork's training framework and are not independent training paradigms.

## Numerical correction and provenance

Original BF16 scoring failed batch parity for Llama. That failure and all negative controls are retained under v1. The separately frozen v2 keeps original stored BF16 parameters but promotes embeddings, activations, attention/residual arithmetic and temporary linear-weight casts to FP32. No parameter learning or downstream accuracy guided this numerical correction. Original batch tolerances are unchanged. Eager attention, disabled TF32, batch2 and length512 are fixed; all frozen token traces agree with the real GPU inputs. Llama maximum pilot batch discrepancy is 3.2425e−5; Qwen 1.3113e−5; repeated singles differ by zero. Peak pilot allocations are 15.30GB and 15.39GB (decimal).

Pinned checkpoints/tokenizers: Llama `cba2f842f3f1af2f1b2f0d35e794d789976390c5`; Qwen `6f19fdefb933293d4898bdb59a96f7223d998659`. Both shared snapshots were file-by-file SHA-verified on write/readback. Infra source is `4cde20faec336b8613aa6de2177a6272f7619f25`; frozen execution implementation commit is `15db8cd`. The original registry snapshot is preserved. Both user-approved models are installed in the shared pool; the documented registry proposal is not a claim that an upstream registry PR was merged.

29 scientific tests and 11 operational tests passed, with RED/GREEN evidence retained. The independent numerical replay checked all 3,640 scores, 96 calibrations, 35,248 source rows and 9,600 factorial rows against raw counts/frozen forecasts, with maximum discrepancy 2.23e−16. Original R1 differs only by 3.34e−16 from the archived scalar due to floating aggregation. Original input verification passed. All three PNG figures were visually checked for legible labels/legends and population distinctions.

## Permanent storage, shutdown and costs

Global Volume: `spar-super-lab-workspace` / `cmubcjykw000007jkeffgf2jh`.

Permanent namespace: `/workspace/results/reward_model_outcome_scoring_v2/full_fp32_v2_y6izq36n4259ng/`.

`pilot_controller_final.tar.gz` contains complete raw score/attempt/pilot/storage receipts and logs. It was readback-SHA verified and independently downloaded/reloaded locally. `FINAL_SCIENTIFIC_ANALYSIS.tar.gz` contains sealed fits/evaluation/report/three figures and the exact frozen execution bundle; 9,679,174 bytes, SHA256 `b73f8ec99b828608b026420fa0827d4cf43281a28ee9744404988a9d00e70362`, also readback verified. Later local independent numerical verification, visual QA, accounting and this handoff are recorded in the repository alongside those immutable archives.

All five experiment-owned pilot/debug/full Pods are confirmed terminated or absent in a fresh account check; other lab Pods were untouched. The full-run Pod was RTX PRO 4000 Blackwell 24GB at $0.57/hour. Estimated combined GPU plus container-disk expenditure across all five attempts is **$0.6160**, excluding retained checkpoint storage/request fees. This is a lifecycle estimate, **not an invoice**. The same original $20 cap applies, with $1 prior-attempt and $12 storage/request reserves in the launch controls. About 30.18GB of retained model snapshots remain in approved permanent storage, incurring ongoing storage charges under maintainer responsibility. No indefinite-retention price or exact invoice is claimed.

## Limitations and next steps

This is an exploratory new-baseline analysis of a factorial bank whose original errors and labels had already been examined, including during the source parity audit. Code-level training isolation is not complete researcher blindness. Adaptive source sampling, 50 finite families, domain/construction dependence, shared reward-model training and prompt-response quality versus world-state desirability limit interpretation. CIs condition on fitted coefficients and do not include retraining variance. Small observed effects should not motivate post-hoc prompt selection or claims about internal rewards. Preserve this negative/ambiguous result; any new prompt/model ensemble or genuinely prospective test needs a separate preregistered experiment. No task-preference experiment or new sampling was begun.

See `REPRODUCE.sh` for offline commands and `reloaded/pilot_live_v1/scores/report/RESULTS.md` for full tables. Checkpoints, secrets and local caches are excluded from Git artifacts; immutable score and scientific archives preserve the full run.
