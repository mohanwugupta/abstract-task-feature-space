"""Candidate diagnostic arithmetic must match a genuine FP32 cast reference."""
import copy
import pytest
import torch

@pytest.mark.parametrize('family',['llama','qwen3'])
def test_fp32_activations_match_full_cast_without_changing_weights(family):
    from .numerical_precision import fp32_activations
    from transformers import LlamaConfig,LlamaForSequenceClassification,Qwen3Config,Qwen3ForSequenceClassification
    config,cls=(LlamaConfig,LlamaForSequenceClassification) if family=='llama' else (Qwen3Config,Qwen3ForSequenceClassification)
    torch.manual_seed(91)
    cfg=config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=2,num_attention_heads=2,num_key_value_heads=2,head_dim=8,num_labels=1,pad_token_id=0,attention_dropout=0.)
    cfg._attn_implementation='eager'
    model=cls(cfg).to(torch.bfloat16).eval();reference=copy.deepcopy(model).float().eval()
    originals={k:p.clone() for k,p in model.named_parameters()};versions=[p._version for p in model.parameters()]
    ids=torch.tensor([[0,0,1,5,6,2],[1,8,12,4,3,2]]);mask=(ids!=0).long()
    with torch.inference_mode():expected=reference(input_ids=ids,attention_mask=mask,use_cache=False).logits
    with fp32_activations(model),torch.inference_mode():
        actual=model(input_ids=ids,attention_mask=mask,use_cache=False).logits
        assert actual.dtype==torch.float32 and torch.allclose(actual,expected,atol=1e-6,rtol=1e-6)
        assert all(p.dtype==torch.bfloat16 for p in model.parameters())
    assert versions==[p._version for p in model.parameters()]
    assert all(torch.equal(p,originals[k]) for k,p in model.named_parameters())
    with torch.inference_mode():assert model(input_ids=ids,attention_mask=mask,use_cache=False).logits.dtype==torch.bfloat16

def test_precision_context_restores_methods_after_exception():
    from .numerical_precision import fp32_activations
    class Example(torch.nn.Module):
        def __init__(self):
            super().__init__();self.model=torch.nn.Module();self.model.embed_tokens=torch.nn.Embedding(4,3);self.score=torch.nn.Linear(3,1)
    model=Example();embedding=model.model.embed_tokens.forward;linear=model.score.forward
    with pytest.raises(RuntimeError):
        with fp32_activations(model):raise RuntimeError('synthetic interruption')
    assert model.model.embed_tokens.forward==embedding and model.score.forward==linear
