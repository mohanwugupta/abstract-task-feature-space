"""Authorized real-backbone smoke; no reserved or factorial answers."""
from pathlib import Path
from collections import defaultdict
import copy,time,math
import torch
from safetensors.torch import load_file
from .core import *
from .train import new_model,fit_once,infer,initialize_run,training_plan
from .data_contract import training_access,load_training,split_edges

def smoke(prepared,run,snapshot,authorization):
    prepared,run=map(Path,[prepared,run]);auth,deadline=initialize_run(prepared,run,authorization,'smoke');cfg=training_plan(run);out=run/'smoke'
    if (out/'SMOKE_SEAL.json').exists():verify_seal(out/'SMOKE_SEAL.json');return read(out/'SMOKE_REPORT.json')
    records=[]
    with training_access(prepared):
        edges,index,splits=load_training(prepared);train,val=split_edges(edges,index,set(splits['category_groups'][0]));key=lambda e:hashlib.sha256(('smoke20-v1:'+e['pair_id']).encode()).hexdigest()
        def choose(edges,n):
            longest=sorted(edges,key=lambda e:-(len(index[e['a']]['text'])+len(index[e['b']]['text'])))[:2]
            seen={e['pair_id'] for e in longest}
            return longest+[e for e in sorted(edges,key=key) if e['pair_id'] not in seen][:n-2]
        tr,va=choose(train,12),choose(val,8);fixture=tr+va
        for arch in cfg['architectures']:
            require_authorization(authorization,'smoke');torch.cuda.reset_peak_memory_stats();model,tok=new_model(snapshot,arch,cfg['selection_seed'],True)
            before=infer(model.to('cuda'),tok,fixture,index,cfg['max_length'],cfg['microbatch_edges'],'cuda');again=infer(model,tok,fixture,index,cfg['max_length'],cfg['microbatch_edges'],'cuda')
            repeat=max(abs(a['delta']-b['delta']) for a,b in zip(before,again))
            rev=infer(model,tok,[dict(e,a=e['b'],b=e['a']) for e in fixture],index,cfg['max_length'],cfg['microbatch_edges'],'cuda');sym=max(abs(a['delta']+b['delta']) for a,b in zip(before,rev))
            if repeat>1e-5 or sym>1e-5:raise ValueError('Real GPU repeat/symmetry smoke failed')
            result=fit_once(model,tok,tr,va,index,out/arch,epochs=1,lr=1e-5,seed=cfg['selection_seed'],config=cfg,device='cuda',deadline=deadline)
            pp=infer(model,tok,fixture,index,cfg['max_length'],cfg['microbatch_edges'],'cuda');model.load_state_dict(load_file(str(out/arch/'epoch_1/weights.safetensors')));reload=infer(model,tok,fixture,index,cfg['max_length'],cfg['microbatch_edges'],'cuda')
            reload_error=max(abs(a['delta']-b['delta']) for a,b in zip(pp,reload))
            if reload_error>1e-5:raise ValueError('Checkpoint reload parity failed')
            h=result['history'][0];records.append(dict(architecture=arch,repeat_max_abs=repeat,swap_max_abs=sym,reload_max_abs=reload_error,**h,initial_backbone=result['contract']['initial_backbone_sha256'],initial_head=result['contract']['initial_head_sha256']))
            del model;torch.cuda.empty_cache()
        if len({r['initial_backbone'] for r in records})!=1 or len({r['initial_head'] for r in records})!=1:raise ValueError('Smoke paired initialization mismatch')
        # Conservative estimate from actual training/validation passes, not a
        # promise based on a149M parameter count or8B inference throughput.
        fold_sizes=[tuple(map(len,split_edges(edges,index,set(c)))) for c in splits['category_groups']]
        projection=[]
        for r in records:
            training_edges=2*3*sum(a for a,b in fold_sizes)+3*3*len(edges)
            validation_edges=2*3*sum(b for a,b in fold_sizes)
            rate=r['edges_per_second'];seconds=(2*training_edges+validation_edges)/max(rate,1e-9)*1.5
            projection.append(dict(architecture=r['architecture'],projected_training_edges=training_edges,validation_edges=validation_edges,conservative_seconds=seconds,extra_factor=1.5,note='Includes fixed-training diagnostics and validation at training throughput; I/O/secondary-copy allowance added separately'))
    report=dict(status='PASS_BOTH_REAL_GPU_SMOKES',fixture_pairs=20,fold=0,training_pairs=12,validation_pairs=8,records=records,projection=projection,total_projected_gpu_seconds=sum(r['conservative_seconds'] for r in projection),full_run_requires_separate_measured_budget_approval=True,code_hashes=code_hashes(),runtime=runtime(),new_preferences=0)
    freeze(out/'SMOKE_REPORT.json',report);seal(out/'SMOKE_SEAL.json',[out/'SMOKE_REPORT.json']+list(out.glob('*/FIT_SEAL.json')));return report
