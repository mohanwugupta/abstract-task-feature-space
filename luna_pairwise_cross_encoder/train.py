"""Observed-count training only. This module never imports evaluation targets."""
from pathlib import Path
from contextlib import nullcontext
import math,time,os,json,random
import numpy as np
import torch
from torch.optim import AdamW
from safetensors.torch import save_file,load_file
from .core import *
from .models import ChoiceEncoder,tokenize,state_hash,load_backbone
from .losses import count_numerators
from .data_contract import training_access,load_training,split_edges

def tensors(edges,index,architecture,tok,cap,device):
    a=[index[e['a']]['text'] for e in edges];b=[index[e['b']]['text'] for e in edges]
    cells=torch.tensor([[[c['q'],c['k'],c['n']] for c in e['cells']] for e in edges],dtype=torch.float32,device=device)
    return tokenize(tok,a,b,architecture,cap,device),cells

def autocast(device):
    return torch.autocast('cuda',dtype=torch.bfloat16) if str(device).startswith('cuda') and torch.cuda.is_bf16_supported() else nullcontext()

def infer(model,tok,edges,index,cap,micro=4,device='cpu'):
    model.eval();rr=[]
    with torch.inference_mode():
        if model.architecture=='independent':
            # One actual scalar per unique outcome, reused in every comparison.
            # This also prevents batch-shape numerical drift from masquerading
            # as pair-dependent evidence in the independent control.
            ids=sorted({e[k] for e in edges for k in ['a','b']});scores={}
            for start in range(0,len(ids),micro):
                batch=ids[start:start+micro];texts=[index[i]['text'] for i in batch]
                tokens=tokenize(tok,texts,texts,'independent',cap,device)['a']
                with autocast(device):values=model.scalar(tokens)
                if not torch.isfinite(values).all():raise ValueError('Nonfinite scalar score')
                scores.update(zip(batch,values.float().cpu().tolist()))
            gamma=float(model.gamma.detach().cpu())
            return [dict(pair_id=e['pair_id'],delta=scores[e['a']]-scores[e['b']],gamma=gamma,score_a=scores[e['a']],score_b=scores[e['b']]) for e in edges]
        for start in range(0,len(edges),micro):
            batch=edges[start:start+micro]
            tokens=tokenize(tok,[index[e['a']]['text'] for e in batch],[index[e['b']]['text'] for e in batch],model.architecture,cap,device)
            with autocast(device):z=model(tokens)
            if not torch.isfinite(z).all():raise ValueError('Nonfinite prediction')
            for e,v in zip(batch,z.cpu().tolist()):rr.append(dict(pair_id=e['pair_id'],delta=float(v),gamma=float(model.gamma.detach().cpu())))
    return rr

def validate(model,tok,edges,index,cap,micro,device):
    pred={r['pair_id']:r for r in infer(model,tok,edges,index,cap,micro,device)};numerator=0.;n=0
    for e in edges:
        r=pred[e['pair_id']]
        for c in e['cells']:
            z=r['delta']+r['gamma']*c['q'];numerator+=float(c['n']*np.logaddexp(0,z)-c['k']*z);n+=c['n']
    if n<=0:raise ValueError('Empty validation')
    return dict(nll_sum=numerator,n_valid=n,judgment_logloss=numerator/n,predictions=list(pred.values()))

def save_weights(model,path):
    path=Path(path)
    if path.exists():raise ValueError('Do not overwrite a scientific checkpoint')
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix('.tmp')
    save_file({k:v.detach().cpu().contiguous() for k,v in model.state_dict().items()},str(tmp));os.replace(tmp,path)

def fit_once(model,tok,training,validation,index,out,*,epochs,lr,seed,config,device='cpu',deadline=None):
    """Identical algorithm for real fits and small randomized CPU fixtures.

    Scientific end-of-epoch weights/predictions are immutable. Optimizer/RNG
    resume state is a separate local scratch file, not a public model artifact.
    A crash after an epoch receipt but before its resume receipt fails closed.
    """
    out=Path(out);out.mkdir(parents=True,exist_ok=True);seed_all(seed);model.to(device)
    config_hash=hashlib.sha256(canonical(config).encode()).hexdigest()
    contract=dict(architecture=model.architecture,seed=seed,lr=lr,epochs=epochs,config_sha256=config_hash,training_ids=[e['pair_id'] for e in training],validation_ids=[e['pair_id'] for e in validation],initial_backbone_sha256=state_hash(model.encoder),initial_head_sha256=state_hash(model.head),order_supported=model.gamma.requires_grad)
    freeze(out/'FIT_CONTRACT.json',contract)
    if (out/'FIT_COMPLETE.json').exists():verify_seal(out/'FIT_SEAL.json');return read(out/'FIT_COMPLETE.json')
    decay=[];no_decay=[]
    for name,p in model.named_parameters():
        if p.requires_grad:(no_decay if name=='gamma' or p.ndim<2 else decay).append(p)
    opt=AdamW([dict(params=decay,weight_decay=config['weight_decay']),dict(params=no_decay,weight_decay=0.)],lr=lr,betas=tuple(config['adam_betas']),eps=config['adam_eps'])
    n_valid=sum(c['n'] for e in training for c in e['cells']);effective=config['effective_batch_edges'];micro=config['microbatch_edges'];steps_epoch=math.ceil(len(training)/effective);total_steps=steps_epoch*epochs;warmup=max(1,round(total_steps*config['warmup_fraction']))
    def multiplier(step):return (step+1)/warmup if step<warmup else max(0.,(total_steps-step)/max(1,total_steps-warmup))
    sched=torch.optim.lr_scheduler.LambdaLR(opt,multiplier);rng=np.random.default_rng(seed);start_epoch=0;history=[]
    resume=out/'scratch_resume.pt';resume_meta=out/'scratch_resume.json'
    completed=sorted(out.glob('epoch_*/EPOCH_SEAL.json'))
    if completed:
        if not resume_meta.exists() or not resume.exists() or sha(resume)!=read(resume_meta)['sha256']:raise ValueError('No verified resume state; preserve incomplete attempt')
        state=torch.load(resume,map_location='cpu',weights_only=False);start_epoch=state['epoch']
        if start_epoch!=len(completed):raise ValueError('Ambiguous epoch/resume boundary; no silent replay')
        for s in completed:verify_seal(s)
        model.load_state_dict(load_file(str(out/f'epoch_{start_epoch}/weights.safetensors')));opt.load_state_dict(state['optimizer']);sched.load_state_dict(state['scheduler']);rng.bit_generator.state=state['numpy_rng'];torch.set_rng_state(state['torch_rng']);random.setstate(state['python_rng'])
        if str(device).startswith('cuda'):torch.cuda.set_rng_state_all(state['cuda_rng'])
        history=[read(out/f'epoch_{i}/METRICS.json') for i in range(1,start_epoch+1)]
    for epoch in range(start_epoch+1,epochs+1):
        epochdir=out/f'epoch_{epoch}'
        if epochdir.exists():raise ValueError('Incomplete epoch directory exists; use explicit new attempt')
        epochdir.mkdir();started=time.monotonic();model.train();accum=0.;norms=[]
        permutation=rng.permutation(len(training)).tolist()
        for start in range(0,len(training),effective):
            if deadline is not None and time.time()>=deadline:raise TimeoutError('Authorized absolute GPU window exhausted')
            group=[training[i] for i in permutation[start:start+effective]];opt.zero_grad(set_to_none=True)
            for j in range(0,len(group),micro):
                batch=group[j:j+micro];tokens,cells=tensors(batch,index,model.architecture,tok,config['max_length'],device)
                with autocast(device):z=model(tokens)
                nums=count_numerators(z,model.gamma,cells)
                if not torch.isfinite(nums).all():raise ValueError('Nonfinite loss')
                # Uniform EDGE minibatches estimate the global judgment-normalized objective.
                loss=nums.sum()*len(training)/(n_valid*len(group));loss.backward();accum+=float(nums.detach().sum().cpu())
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),config['gradient_clip'],error_if_nonfinite=True);norms.append(float(norm));opt.step();sched.step()
        if str(device).startswith('cuda'):torch.cuda.synchronize()
        train_seconds=time.monotonic()-started
        v=validate(model,tok,validation,index,config['max_length'],micro,device) if validation else dict(nll_sum=0.,n_valid=0,judgment_logloss=None,predictions=[])
        # Retain in-sample diagnostics using the same final epoch model.
        tr=validate(model,tok,training,index,config['max_length'],micro,device)
        metrics=dict(epoch=epoch,training_online_logloss=accum/n_valid,training_fixed_logloss=tr['judgment_logloss'],validation_logloss=v['judgment_logloss'],validation_nll_sum=v['nll_sum'],validation_n_valid=v['n_valid'],training_n_valid=n_valid,training_edges=len(training),train_seconds=train_seconds,edges_per_second=len(training)/max(train_seconds,1e-9),max_unclipped_gradient_norm=max(norms),optimizer_steps=steps_epoch,lr=lr,peak_cuda_bytes=torch.cuda.max_memory_allocated() if str(device).startswith('cuda') else 0)
        save_weights(model,epochdir/'weights.safetensors');freeze(epochdir/'METRICS.json',metrics);freeze(epochdir/'VALIDATION_PREDICTIONS.json',dict(rows=v['predictions']))
        seal(epochdir/'EPOCH_SEAL.json',list(epochdir.iterdir()))
        state=dict(epoch=epoch,optimizer=opt.state_dict(),scheduler=sched.state_dict(),numpy_rng=rng.bit_generator.state,torch_rng=torch.get_rng_state(),python_rng=random.getstate(),cuda_rng=torch.cuda.get_rng_state_all() if str(device).startswith('cuda') else [])
        tmp=out/'scratch_resume.tmp';torch.save(state,tmp);os.replace(tmp,resume);tmpmeta=out/'scratch_resume_meta.tmp';tmpmeta.write_text(json.dumps(dict(epoch=epoch,sha256=sha(resume)))+'\n');os.replace(tmpmeta,resume_meta)
        history.append(metrics)
    status=dict(status='FIT_COMPLETE',history=history,contract=contract,runtime=runtime(),last_epoch=epochs)
    freeze(out/'FIT_COMPLETE.json',status);seal(out/'FIT_SEAL.json',[out/'FIT_CONTRACT.json',out/'FIT_COMPLETE.json']+list(out.glob('epoch_*/EPOCH_SEAL.json')));return status

def new_model(snapshot,arch,seed,order):
    seed_all(seed);encoder,tok=load_backbone(snapshot,read(PACKAGE/'model_metadata/MODEL.lock.json'))
    return ChoiceEncoder(encoder,arch,seed,order),tok

def training_plan(run):
    cfg=plan();path=Path(run)/'ENGINEERING_CONFIG.json'
    if path.exists():
        micro=read(path)['microbatch_edges']
        if micro not in [1,2,4,8,16]:raise ValueError('Microbatch must divide the frozen16-edge batch')
        cfg=dict(cfg,microbatch_edges=micro)
    return cfg

def initialize_run(prepared,run,authorization,stage):
    auth=require_authorization(authorization,stage)
    if not torch.cuda.is_available():raise ValueError('Production training requires authorized RunPod GPU; CPU uses tiny tests only')
    assert_code(read(Path(prepared)/'PREFLIGHT_SEAL.json')['code_hashes']);verify_seal(Path(prepared)/'TRAINING_SEAL.json')
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    # Persist only nonsecret authorization fields, never arbitrary supplied
    # environment data or credentials. Each new stage/cap has a distinct receipt.
    keys=['authorized','stages','pod_id','independent_shutdown_verified','checkpoint_approved','max_compute_hours','gpu_rate_usd_hour','compute_cap_usd','non_compute_allowance_usd','total_cap_usd','started_utc','deadline_utc','approval_reference']
    receipt={k:auth[k] for k in keys if k in auth}
    freeze(run/'authorizations'/(stage+'_'+hashlib.sha256(canonical(receipt).encode()).hexdigest()[:16]+'.json'),receipt)
    freeze(run/'RUN_CONTRACT.json',dict(code_hashes=code_hashes(),training_seal=sha(Path(prepared)/'TRAINING_SEAL.json'),input_seal=sha(Path(prepared)/'INPUT_SEAL.json'),plan=training_plan(run),backbone=read(PACKAGE/'model_metadata/MODEL.lock.json')))
    return auth,datetime.fromisoformat(auth['deadline_utc']).timestamp()

def select(prepared,run,snapshot,authorization):
    prepared,run=map(Path,[prepared,run]);auth,deadline=initialize_run(prepared,run,authorization,'select');cfg=training_plan(run)
    if not (run/'smoke/SMOKE_SEAL.json').exists():raise ValueError('Both real GPU smoke tests required')
    verify_seal(run/'smoke/SMOKE_SEAL.json')
    if (run/'selection/SELECTION_SEAL.json').exists():verify_seal(run/'selection/SELECTION_SEAL.json');return read(run/'selection/source_only_selection.json')
    with training_access(prepared):
        edges,index,splits=load_training(prepared);pooled=defaultdict(lambda:dict(nll_sum=0.,n_valid=0));foldrows=[];initials=[]
        for arch in cfg['architectures']:
            for fold,categories in enumerate(splits['category_groups']):
                tr,va=split_edges(edges,index,set(categories))
                for lr in cfg['learning_rates']:
                    require_authorization(authorization,'select');model,tok=new_model(snapshot,arch,cfg['selection_seed'],True)
                    path=run/'selection'/f'{arch}_fold{fold}_lr{lr:g}'
                    result=fit_once(model,tok,tr,va,index,path,epochs=3,lr=lr,seed=cfg['selection_seed'],config=cfg,device='cuda',deadline=deadline)
                    initials.append(result['contract']['initial_backbone_sha256'])
                    for m in result['history']:
                        key=(arch,lr,m['epoch']);pooled[key]['nll_sum']+=m['validation_nll_sum'];pooled[key]['n_valid']+=m['validation_n_valid'];foldrows.append(dict(architecture=arch,fold=fold,**m))
                    del model;torch.cuda.empty_cache()
        if len(set(initials))!=1:raise ValueError('Backbone initialization did not match across architectures/folds')
        chosen={};candidates=[]
        for arch in cfg['architectures']:
            rr=[dict(architecture=a,learning_rate=lr,epoch=ep,judgment_logloss=v['nll_sum']/v['n_valid'],**v) for (a,lr,ep),v in pooled.items() if a==arch];candidates+=rr
            chosen[arch]=min(rr,key=lambda r:(r['judgment_logloss'],r['learning_rate'],r['epoch']))
    out=run/'selection';table(out/'fold_metrics.csv',foldrows);table(out/'pooled_candidates.csv',candidates)
    result=dict(status='SOURCE_SELECTION_COMPLETE',chosen=chosen,selection_seed=cfg['selection_seed'],fold_runs=20,source_only=True,initial_backbone_sha256=initials[0],code_hashes=code_hashes(),note='Overlapping held-category validation appearances are pooled as predeclared; not independent reserved evaluation')
    freeze(out/'source_only_selection.json',result);seal(out/'SELECTION_SEAL.json',[out/'source_only_selection.json',out/'fold_metrics.csv',out/'pooled_candidates.csv']+list(out.glob('*/FIT_SEAL.json')));return result

def final_fit(prepared,run,snapshot,authorization):
    prepared,run=map(Path,[prepared,run]);auth,deadline=initialize_run(prepared,run,authorization,'final-fit');verify_seal(run/'selection/SELECTION_SEAL.json');selection=read(run/'selection/source_only_selection.json');cfg=training_plan(run);records=[]
    with training_access(prepared):
        edges,index,_=load_training(prepared)
        for arch in cfg['architectures']:
            chosen=selection['chosen'][arch]
            for seed in cfg['final_seeds']:
                require_authorization(authorization,'final-fit');model,tok=new_model(snapshot,arch,seed,True);path=run/'final'/f'{arch}_seed{seed}'
                result=fit_once(model,tok,edges,[],index,path,epochs=chosen['epoch'],lr=chosen['learning_rate'],seed=seed,config=cfg,device='cuda',deadline=deadline)
                records.append(dict(architecture=arch,seed=seed,path=str(path.relative_to(run)),epoch=chosen['epoch'],backbone_initial=result['contract']['initial_backbone_sha256'],head_initial=result['contract']['initial_head_sha256']))
                del model;torch.cuda.empty_cache()
    for seed in cfg['final_seeds']:
        rr=[r for r in records if r['seed']==seed]
        if len({r['backbone_initial'] for r in rr})!=1 or len({r['head_initial'] for r in rr})!=1:raise ValueError('Paired-seed initializations differ')
    freeze(run/'final/FINAL_FITS.json',dict(rows=records,selection_sha256=sha(run/'selection/SELECTION_SEAL.json'),code_hashes=code_hashes()))
    seal(run/'final/FINAL_FITS_SEAL.json',[run/'final/FINAL_FITS.json']+list((run/'final').glob('*/FIT_SEAL.json')))
    return dict(status='SIX_FINAL_FITS_COMPLETE',fits=6)

from collections import defaultdict
