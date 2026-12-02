"""Reference non-generative Transformers interface, local checkpoint only."""
import numpy as np
from .core import FRAMES,digest

def messages(text,framing):
    if framing not in FRAMES or not isinstance(text,str) or not text:raise ValueError('Exact nonempty outcome and registered framing required')
    return [dict(role='user',content=FRAMES[framing]),dict(role='assistant',content=text)]

def render(tokenizer,text,framing,max_length):
    m=messages(text,framing)
    ids=tokenizer.apply_chat_template(m,tokenize=True,add_generation_prompt=False)
    if not isinstance(ids,list) or not ids or any(type(x)!=int for x in ids):raise ValueError('One unpadded token sequence required')
    if len(ids)>max_length:raise ValueError('Input exceeds frozen maximum; never truncate')
    if tokenizer.bos_token_id is not None and ids[:2]==[tokenizer.bos_token_id]*2:raise ValueError('Duplicate BOS')
    return dict(input_ids=ids,attention_mask=[1]*len(ids),formatted_token_count=len(ids),truncated=False,
                input_sha256=digest(ids),decoded=tokenizer.decode(ids,skip_special_tokens=False))

def extract_logits(logits,n):
    if hasattr(logits,'detach'):logits=logits.detach().float().cpu().numpy()
    a=np.asarray(logits)
    if a.shape!=(n,1) or not np.isfinite(a).all():raise ValueError('Expected exactly one finite raw classifier logit per input')
    return [float(x) for x in a[:,0]]

class TransformersReward:
    def __init__(self,tokenizer,model,*,device='cpu',max_length=512):
        if model.config.num_labels!=1:raise ValueError('Reward head must have one label')
        if tokenizer.pad_token_id is None or tokenizer.pad_token_id!=model.config.pad_token_id:raise ValueError('Checkpoint/tokenizer PAD mismatch; no new token or EOS substitution')
        tokenizer.padding_side='left';self.tokenizer=tokenizer;self.model=model.eval();self.device=device;self.max_length=max_length
        self.model.requires_grad_(False)
        from .numerical_precision import fp32_activations
        self.precision_context=fp32_activations(self.model);self.precision_context.__enter__()
    def score(self,texts,framing):
        import torch
        rr=[render(self.tokenizer,t,framing,self.max_length) for t in texts]
        batch=self.tokenizer.pad([{k:r[k] for k in ['input_ids','attention_mask']} for r in rr],padding=True,return_tensors='pt')
        batch={k:v.to(self.device) for k,v in batch.items()}
        with torch.inference_mode():v=self.model(**batch,use_cache=False).logits
        for r in rr:r['raw_logit_dtype']=str(v.dtype)
        return extract_logits(v,len(rr)),rr


def load_local(spec,path,max_length):
    import torch
    from transformers import AutoTokenizer,AutoModelForSequenceClassification
    if not torch.cuda.is_available() or torch.cuda.device_count()!=1 or not torch.cuda.is_bf16_supported():raise ValueError('Exactly one BF16-capable GPU required')
    torch.manual_seed(20261201);torch.use_deterministic_algorithms(True);torch.backends.cuda.matmul.allow_tf32=False
    tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
    model,info=AutoModelForSequenceClassification.from_pretrained(str(path),local_files_only=True,trust_remote_code=False,torch_dtype=torch.bfloat16,device_map={'':'cuda:0'},attn_implementation='eager',output_loading_info=True)
    if info['missing_keys'] or info['unexpected_keys'] or info.get('mismatched_keys'):raise ValueError('Incomplete/mismatched checkpoint; never initialize a missing reward head')
    if model.config.model_type!=spec['architecture'] or model.config.num_labels!=1:raise ValueError('Wrong checkpoint architecture/head')
    return TransformersReward(tok,model,device='cuda:0',max_length=max_length)
