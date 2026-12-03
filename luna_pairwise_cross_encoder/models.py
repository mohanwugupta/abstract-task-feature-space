"""Identical shared backbone, first special token pooling, two input architectures."""
import hashlib
import torch
from torch import nn

def state_hash(model):
    h=hashlib.sha256()
    for name,value in sorted(model.state_dict().items()):
        h.update(name.encode());h.update(value.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()

class ChoiceEncoder(nn.Module):
    def __init__(self,encoder,architecture,seed,order_supported):
        super().__init__()
        if architecture not in ['independent','cross']:raise ValueError('Only the two prespecified architectures')
        self.encoder=encoder;self.architecture=architecture
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed);self.head=nn.Linear(encoder.config.hidden_size,1,bias=False)
            nn.init.normal_(self.head.weight,mean=0.,std=.02)
        self.gamma=nn.Parameter(torch.zeros(()),requires_grad=order_supported)
    def scalar(self,tokens):
        hidden=self.encoder(**tokens).last_hidden_state
        return self.head(hidden[:,0,:]).squeeze(-1).float()
    def forward(self,batch):
        if self.architecture=='independent':return self.scalar(batch['a'])-self.scalar(batch['b'])
        return .5*(self.scalar(batch['ab'])-self.scalar(batch['ba']))

def tokenize(tokenizer,a,b,architecture,max_length,device='cpu'):
    if tokenizer.padding_side!='right':raise ValueError('First-special-token pooling requires right padding')
    def enc(first,second=None):
        out=tokenizer(first,text_pair=second,padding=True,truncation=False,return_tensors='pt')
        out={k:v.to(device) for k,v in out.items() if k in ['input_ids','attention_mask']}
        if out['input_ids'].shape[1]>max_length:raise ValueError('Input length exceeds frozen cap; no truncation')
        if not torch.all(out['input_ids'][:,0]==tokenizer.cls_token_id):raise ValueError('First representation is not the verified special token')
        return out
    if architecture=='independent':return dict(a=enc(a),b=enc(b))
    if architecture=='cross':return dict(ab=enc(a,b),ba=enc(b,a))
    raise ValueError('Unknown architecture')

def load_backbone(snapshot,lock):
    from pathlib import Path
    from transformers import AutoModel,AutoTokenizer
    from .core import sha
    snapshot=Path(snapshot)
    for name,entry in lock['metadata'].items():
        if name!='README.md' and sha(snapshot/name)!=entry['sha256']:raise ValueError('Snapshot metadata mismatch: '+name)
    for row in lock['weights']:
        if sha(snapshot/row['rfilename'])!=row['lfs']['sha256']:raise ValueError('Checkpoint SHA mismatch')
    tok=AutoTokenizer.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False);tok.padding_side='right'
    model=AutoModel.from_pretrained(snapshot,local_files_only=True,trust_remote_code=False,attn_implementation='eager',reference_compile=False,torch_dtype=torch.float32)
    return model,tok
