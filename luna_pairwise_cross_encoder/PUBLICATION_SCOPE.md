# Code-only review publication

This branch publishes the implementation, public ModernBERT metadata/tokenizer, supplied specification and aggregate preflight reports only. The complete data-bearing preflight, immutable input exports, test evidence and execution bundle remain in the original local study commit e091f67 on codex/luna-pairwise-cross-encoder-v1. No blocked data-bearing commit is an ancestor of this review branch.

The GitHub upload of those input exports was rejected by automatic approval review because it may expose nonpublic datasets. They are not transferred by this branch. Only the authorized20-pair real smoke training is complete; full source selection/final-study evaluation have NOT RUN. The smoke and pinned cache addition were separately authorized by the user up to$5; publication itself grants no further paid/full-run scope.

Synthetic tests can run without those inputs using the isolated interpreter and `python -m pytest luna_pairwise_cross_encoder/tests -q`. Full audit/verification/training requires the verified local preflight or an explicitly approved secure transfer of its bundle; the missing-input guard should fail on a checkout lacking it. Preserve the original local handoff and seals. The code-only PR is stacked on the previously published Skywork study branch to retain that existing source dependency without modifying it.
