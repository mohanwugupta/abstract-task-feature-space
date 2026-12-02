"""Numerical debugging only: existing Llama, existing 20 texts, no model edits."""
import os,json,shutil,hashlib,time,tarfile,types
from pathlib import Path
ROOT=Path('/root/scratch/rm_pilot');ROOT.mkdir(parents=True,exist_ok=True)
def write(name,value):(ROOT/name).write_text(json.dumps(value,indent=2)+'\n')
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def persist(stage):
    archive=Path('/root/scratch')/('debug_'+stage+'.tar.gz')
    with tarfile.open(archive,'w:gz') as t:t.add(ROOT,arcname='diagnostic')
    target=Path('/workspace/results/reward_model_outcome_scoring_v1')/('pilot_live_v1_'+os.environ['RUNPOD_POD_ID'])/archive.name
    target.parent.mkdir(parents=True,exist_ok=True);assert not target.exists();shutil.copyfile(archive,target);assert sha(target)==sha(archive)
    write('PERSISTENCE_'+stage+'.json',dict(path=str(target),sha256=sha(target),verified=True))

def main():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_DISABLE_XET='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TOKENIZERS_PARALLELISM='false')
    import torch,numpy as np
    from reward_model_baselines.core import settings,DEFAULT,read,metadata
    from reward_model_baselines.adapter import load_local,render
    from reward_model_baselines.score_outcomes import verify_snapshot
    import transformers.models.llama.modeling_llama as llama
    cfg=settings();mid='skywork_v2_llama8b';spec=cfg['models'][mid];auth=read(ROOT/'AUTHORIZATION.json');local=Path(auth['approved_model_paths'][mid]);shared=Path(spec['shared_path']);local.mkdir(parents=True,exist_ok=True)
    # Read-only reuse of the already verified shared checkpoint; no HF downloads.
    names=list(spec['metadata_files'])+[w['rfilename'] for w in spec['weight_files']]+['model.safetensors.index.json']
    for name in names:shutil.copyfile(shared/name,local/name)
    verify_snapshot(spec,local)
    adapter=load_local(spec,local,512);tok=adapter.tokenizer;model=adapter.model
    write('DEBUG_RUNTIME.json',dict(runtime=metadata(),scope='NUMERICAL_DIAGNOSTICS_ONLY',model=mid,revision=spec['revision'],new_preferences=0,new_outcomes=0,checkpoint_downloaded=False))
    ids=set(read(DEFAULT/'PILOT_ROSTER.json')['outcome_ids']);roster=[r for r in read(DEFAULT/'OUTCOME_ROSTER.json')['rows'] if r['outcome_id'] in ids]
    original_eager=llama.eager_attention_forward;linear_modules=[m for m in model.modules() if isinstance(m,torch.nn.Linear)];original_linears=[m.forward for m in linear_modules]
    weight=model.score.weight.detach().float().cpu();parameter_versions=[p._version for p in model.parameters()]
    original_embedding=model.model.embed_tokens.forward
    def float_embedding(module,*args,**kwargs):return original_embedding(*args,**kwargs).float()
    model.model.embed_tokens.forward=types.MethodType(float_embedding,model.model.embed_tokens)
    def precise_linear(module,x):return torch.nn.functional.linear(x.float(),module.weight.float(),None if module.bias is None else module.bias.float()).to(x.dtype)
    def precise_attention(module,query,key,value,attention_mask,scaling,dropout=0.,**kwargs):
        assert dropout==0.
        kk=llama.repeat_kv(key,module.num_key_value_groups);vv=llama.repeat_kv(value,module.num_key_value_groups)
        a=torch.matmul(query.float(),kk.float().transpose(2,3))*scaling
        if attention_mask is not None:a=a+attention_mask[:,:,:,:kk.shape[-2]].float()
        a=torch.nn.functional.softmax(a,dim=-1,dtype=torch.float32)
        return torch.matmul(a,vv.float()).transpose(1,2).contiguous().to(query.dtype),a.to(query.dtype)
    current={}
    def capture(module,args):
        h=args[0];current['h']=h[torch.arange(h.shape[0],device=h.device),current['last']].detach().float().cpu()
    hook=model.score.register_forward_pre_hook(capture)
    def score(texts,frame,padding='left',explicit_positions=False,width=None):
        tok.padding_side=padding;tr=[render(tok,t,frame,512) for t in texts]
        kw=dict(padding=True,return_tensors='pt') if width is None else dict(padding='max_length',max_length=width,return_tensors='pt')
        batch=tok.pad([{k:r[k] for k in ['input_ids','attention_mask']} for r in tr],**kw);batch={k:v.to('cuda:0') for k,v in batch.items()}
        mask=batch['attention_mask'];last=((batch['input_ids']!=tok.pad_token_id).int()*torch.arange(mask.shape[1],device='cuda:0')).argmax(-1);current['last']=last
        for j,r in enumerate(tr):assert batch['input_ids'][j][mask[j].bool()].tolist()==r['input_ids']
        if explicit_positions:batch['position_ids']=(mask.long().cumsum(-1)-1).masked_fill(mask==0,0)
        with torch.inference_mode():out=model(**batch,use_cache=False).logits.detach().float().cpu()
        assert out.shape==(len(texts),1) and torch.isfinite(out).all()
        hidden=current['h'];manual=(hidden@weight.T)[:,0]
        return out[:,0].tolist(),hidden,manual.tolist(),dict(lengths=[r['formatted_token_count'] for r in tr],padded_width=mask.shape[1],last_positions=last.cpu().tolist())
    results=[];baselines={}
    variants=[('fp32_activations',True,True,False)]
    for variant,strict,linear,attention in variants:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=not strict
        for module,original in zip(linear_modules,original_linears):module.forward=types.MethodType(precise_linear,module) if linear else original
        llama.eager_attention_forward=precise_attention if attention else original_eager
        for frame in cfg['framings']:
            singles=[];hidden=[];manual=[]
            for r in roster:
                s,h,m,trace=score([r['text']],frame);singles+=s;hidden.append(h[0]);manual+=m
            if frame not in baselines:baselines[frame]=singles
            repeated=[score([r['text']],frame)[0][0] for r in roster]
            write('FP32_REPEAT_'+frame+'.json',dict(single=singles,repeated=repeated,max_abs=max(abs(a-b) for a,b in zip(singles,repeated))))
            for condition,padding,positions,duplicate in [('paired_left_default','left',False,False),('paired_left_positions','left',True,False),('paired_right_default','right',False,False),('duplicate_no_padding','left',False,True)]:
                if variant!='original' and condition in ['paired_left_positions','paired_right_default']:continue
                values=[];hidden_errors=[];head_values=[];traces=[]
                if duplicate:
                    for i,r in enumerate(roster):
                        s,h,m,tr=score([r['text'],r['text']],frame,padding,positions);values.append(s[0]);head_values.append(m[0]);hidden_errors.append(float((h[0]-hidden[i]).abs().max()));traces.append(tr)
                else:
                    for i in range(0,len(roster),2):
                        s,h,m,tr=score([r['text'] for r in roster[i:i+2]],frame,padding,positions);values+=s;head_values+=m;hidden_errors.extend(float((h[j]-hidden[i+j]).abs().max()) for j in range(len(s)));traces.append(tr)
                a=np.array(singles);b=np.array(values);tolerance=cfg['batch_atol']+cfg['batch_rtol']*abs(b)
                results.append(dict(variant=variant,framing=frame,condition=condition,ids=[r['outcome_id'] for r in roster],single=singles,batched=values,manual_fp32_head_single=manual,manual_fp32_head_batched=head_values,hidden_max_abs=hidden_errors,traces=traces,max_abs=float(max(abs(a-b))),outside_original_numpy_tolerance=int((abs(a-b)>tolerance).sum()),single_change_from_original=float(max(abs(a-np.array(baselines[frame]))))))
            write('DEBUG_RESULTS_'+variant+'.json',dict(rows=[r for r in results if r['variant']==variant]))
        persist(variant)
    hook.remove();llama.eager_attention_forward=original_eager
    for module,original in zip(linear_modules,original_linears):module.forward=original
    assert parameter_versions==[p._version for p in model.parameters()]
    write('DEBUG_RESULTS.json',dict(status='DIAGNOSTICS_COMPLETE_NOT_A_PASSED_PILOT',rows=results,weights_unchanged=True,production_code_unchanged=True,production_tolerance_unchanged=True,activation_dtype='float32',stored_weight_dtype='bfloat16',within_worker_baseline='FP32 activation singles; compare original scores offline',scope='Existing 20 outcomes; no Qwen or full scoring; no utility labels'))
    persist('complete')

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        write('DEBUG_FAILURE.json',dict(type=type(exc).__name__))
        try:persist('failure')
        except Exception:pass
        raise
