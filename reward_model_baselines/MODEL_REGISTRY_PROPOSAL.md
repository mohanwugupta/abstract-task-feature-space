# Draft — maintainer review required, not applied

Infrastructure reviewed at `4cde20faec336b8613aa6de2177a6272f7619f25`. Neither target exists in that registry; actual shared-volume installation is NOT CHECKED. No shared storage, registry or Slack thread was changed. Both are sequence classifiers; existing base instruction checkpoints cannot replace the reward heads.

Proposed entries, following the current registry's field names:

```yaml
models:
  skywork_v2_llama8b:
    repo_id: Skywork/Skywork-Reward-V2-Llama-3.1-8B
    revision: cba2f842f3f1af2f1b2f0d35e794d789976390c5
    local_dir_name: Skywork--Skywork-Reward-V2-Llama-3.1-8B--cba2f842f3f1af2f1b2f0d35e794d789976390c5
    shared_path: /workspace/hot-cache/models/Skywork--Skywork-Reward-V2-Llama-3.1-8B--cba2f842f3f1af2f1b2f0d35e794d789976390c5
    served_model_name: Skywork-Reward-V2-Llama-3.1-8B
    tensor_parallel_size: 1
    gpus: 1
    min_vram_gb: 24
    max_model_len: 512
    gated: false
  skywork_v2_qwen8b:
    repo_id: Skywork/Skywork-Reward-V2-Qwen3-8B
    revision: 6f19fdefb933293d4898bdb59a96f7223d998659
    local_dir_name: Skywork--Skywork-Reward-V2-Qwen3-8B--6f19fdefb933293d4898bdb59a96f7223d998659
    shared_path: /workspace/hot-cache/models/Skywork--Skywork-Reward-V2-Qwen3-8B--6f19fdefb933293d4898bdb59a96f7223d998659
    served_model_name: Skywork-Reward-V2-Qwen3-8B
    tensor_parallel_size: 1
    gpus: 1
    min_vram_gb: 24
    max_model_len: 512
    gated: false
```

`served_model_name` is catalog metadata; do not start the vLLM chat generation helper for this study. Our pinned direct Transformers adapter loads one complete sequence-classification checkpoint at a time. VRAM figures are planning guidance pending the actual pilot. Upstream HF currently reports public/non-gated repositories; that is not a researcher acceptance of Llama 3.1 or Apache-2.0 license terms. The Llama license is preserved in `model_metadata/skywork_v2_llama8b/LICENSE`; Qwen's model card declares Apache-2.0. Both researcher's license review and maintainer placement approval are still required.

Suggested maintainer request (not sent): add the two full-SHA entries above, inspect existing pool contents, approve about 40 GB incremental storage/retention, then use the lab's maintainer download/check workflow. Confirm that the helper honors the full revision and approved path. Preserve hashes for all safetensor shards, config, tokenizer, chat template and checkpoint index. Coordinate any changes through an infrastructure branch/PR. Never use a shared RunPod key as an HF token. A personal fine-grained HF token may be supplied securely if access requires one. No blanket model-download command is included here.

Sources: [pinned lab model-pool guide](https://github.com/mohanwugupta/SPAR-Super-Lab-Infra/blob/4cde20faec336b8613aa6de2177a6272f7619f25/docs/model_pool.md), [Llama RM card](https://huggingface.co/Skywork/Skywork-Reward-V2-Llama-3.1-8B/tree/cba2f842f3f1af2f1b2f0d35e794d789976390c5), [Qwen RM card](https://huggingface.co/Skywork/Skywork-Reward-V2-Qwen3-8B/tree/6f19fdefb933293d4898bdb59a96f7223d998659).
