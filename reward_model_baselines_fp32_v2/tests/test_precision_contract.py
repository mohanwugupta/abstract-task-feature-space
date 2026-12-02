def test_v2_declares_precision_and_has_distinct_cache_keys():
    from reward_model_baselines_fp32_v2.core import settings
    from reward_model_baselines_fp32_v2.score_outcomes import cache_key
    from reward_model_baselines.core import settings as old_settings
    from reward_model_baselines.score_outcomes import cache_key as old_key
    cfg=settings();mid='skywork_v2_llama8b';row=dict(text_sha256='fixture')
    assert cfg['dtype']=='bfloat16_weights_fp32_activations'
    assert cfg['backend']=='transformers_fp32_activations'
    assert cache_key(cfg,mid,'P_neutral',row)!=old_key(old_settings(),mid,'P_neutral',row)

def test_production_v2_adapter_exports_fp32_with_bf16_weights():
    import torch
    from transformers import LlamaConfig,LlamaForSequenceClassification
    from reward_model_baselines_fp32_v2.adapter import TransformersReward
    class Tokenizer:
        pad_token_id=0;bos_token_id=1
        def apply_chat_template(self,m,**kw):return [1,4,5,2] if len(m[-1]['content'])<10 else [1,4,6,7,8,2]
        def decode(self,ids,**kw):return str(ids)
        def pad(self,rows,**kw):
            n=max(len(r['input_ids']) for r in rows)
            return {k:torch.tensor([[0]*(n-len(r[k]))+r[k] for r in rows]) for k in ['input_ids','attention_mask']}
    cfg=LlamaConfig(vocab_size=16,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,num_labels=1,pad_token_id=0)
    cfg._attn_implementation='eager';model=LlamaForSequenceClassification(cfg).to(torch.bfloat16)
    adapter=TransformersReward(Tokenizer(),model);values,traces=adapter.score(['short','a longer outcome'],'P_neutral')
    assert len(values)==2 and all(t['raw_logit_dtype']=='torch.float32' for t in traces)
    assert all(p.dtype==torch.bfloat16 and not p.requires_grad for p in model.parameters())
