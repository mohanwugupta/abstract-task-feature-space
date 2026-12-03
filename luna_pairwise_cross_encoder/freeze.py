"""Freeze all held-out predictions without opening their answer files."""
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch
from safetensors.torch import load_file
from .core import *
from .train import new_model,infer,initialize_run,training_plan

def probability_record(delta,gamma):
    z=np.array([delta+gamma,delta-gamma],dtype=float)
    lp=-np.logaddexp(0,-z);ln=-np.logaddexp(0,z)
    return dict(q_plus=dict(p=float(np.exp(lp[0])),log_p=float(lp[0]),log_1mp=float(ln[0])),q_minus=dict(p=float(np.exp(lp[1])),log_p=float(lp[1]),log_1mp=float(ln[1])))

def probability_average(rr):
    out={}
    for key in ['q_plus','q_minus']:
        lp=float(np.logaddexp.reduce([r[key]['log_p'] for r in rr])-np.log(len(rr)));ln=float(np.logaddexp.reduce([r[key]['log_1mp'] for r in rr])-np.log(len(rr)))
        out[key]=dict(p=float(np.exp(lp)),log_p=lp,log_1mp=ln)
    return out

def checkpoint_predict(run,path,epoch,arch,seed,snapshot,edges,index):
    verify_seal(Path(path)/f'epoch_{epoch}/EPOCH_SEAL.json')
    model,tok=new_model(snapshot,arch,seed,True);model.load_state_dict(load_file(str(Path(path)/f'epoch_{epoch}/weights.safetensors')));model.to('cuda')
    cfg=training_plan(run);pred=infer(model,tok,edges,index,cfg['max_length'],cfg['microbatch_edges'],'cuda')
    # Exact same edge grouping when checking swaps, so no batch-composition artifact.
    swapped=[dict(e,a=e['b'],b=e['a']) for e in edges[:20]]
    inv=infer(model,tok,swapped,index,cfg['max_length'],cfg['microbatch_edges'],'cuda')
    error=max(abs(p['delta']+q['delta']) for p,q in zip(pred,inv))
    if error>1e-5:raise ValueError('Inference antisymmetry failed')
    records=[dict(r,**probability_record(r['delta'],r['gamma'])) for r in pred]
    del model;torch.cuda.empty_cache()
    return records,error

def freeze_predictions(prepared,run,snapshot,authorization):
    prepared,run=map(Path,[prepared,run]);auth,_=initialize_run(prepared,run,authorization,'freeze')
    assert_code(read(run/'RUN_CONTRACT.json')['code_hashes']);verify_seal(run/'selection/SELECTION_SEAL.json');verify_seal(run/'final/FINAL_FITS_SEAL.json')
    if (run/'predictions/PREDICTION_SEAL.json').exists():verify_seal(run/'predictions/PREDICTION_SEAL.json');return read(run/'predictions/COVERAGE.json')
    index={r['outcome_id']:r for r in read(prepared/'identity/outcomes.json')['rows']};reserved=read(prepared/'identity/reserved_pairs.json')['rows'];factorial=read(prepared/'identity/factorial_pairs.json')['rows'];cfg=plan();selection=read(run/'selection/source_only_selection.json');records=[];errors=[]
    if len(reserved)!=1000 or len(factorial)!=600:raise ValueError('Planned identity coverage differs')
    for arch in cfg['architectures']:
        choice=selection['chosen'][arch];ep=choice['epoch'];lr=choice['learning_rate']
        for fold in range(5):
            edges=[e for e in reserved if e['owner_fold']==fold];path=run/'selection'/f'{arch}_fold{fold}_lr{lr:g}';pp,err=checkpoint_predict(run,path,ep,arch,cfg['selection_seed'],snapshot,edges,index);errors.append(err)
            records.extend(dict(p,architecture=arch,seed='selected_fold',population='category',fold=fold) for p in pp)
        for seed in cfg['final_seeds']:
            path=run/'final'/f'{arch}_seed{seed}'
            for population,edges in [('known',reserved),('factorial',factorial)]:
                pp,err=checkpoint_predict(run,path,ep,arch,seed,snapshot,edges,index);errors.append(err)
                records.extend(dict(p,architecture=arch,seed=seed,population=population) for p in pp)
        for population,edges in [('known',reserved),('factorial',factorial)]:
            bypair=defaultdict(list)
            for r in records:
                if r['architecture']==arch and r['population']==population and r['seed'] in cfg['final_seeds']:bypair[r['pair_id']].append(r)
            for e in edges:
                rr=bypair[e['pair_id']]
                if len(rr)!=3:raise ValueError('Incomplete three-seed probability average')
                records.append(dict(pair_id=e['pair_id'],architecture=arch,seed='mean',population=population,**probability_average(rr)))
    keys=[(r['architecture'],str(r['seed']),r['population'],r['pair_id']) for r in records]
    if len(keys)!=len(set(keys)) or len(keys)!=14800:raise ValueError('Missing/duplicate planned forecast')
    out=run/'predictions';freeze(out/'FORECASTS.json',dict(rows=records))
    result=dict(status='FROZEN_BEFORE_NEW_EVALUATION_TARGET_ACCESS',rows=len(records),architectures=2,known_pairs=1000,category_pairs=1000,factorial_pairs=600,final_seeds=cfg['final_seeds'],max_antisymmetry_abs=max(errors),code_hashes=code_hashes(),selection_seal_sha=sha(run/'selection/SELECTION_SEAL.json'),final_seal_sha=sha(run/'final/FINAL_FITS_SEAL.json'),test_label_access=False,blinding='No labels opened by freeze stage; historical project labels/results previously known')
    freeze(out/'COVERAGE.json',result);seal(out/'PREDICTION_SEAL.json',[out/'FORECASTS.json',out/'COVERAGE.json',run/'selection/SELECTION_SEAL.json',run/'final/FINAL_FITS_SEAL.json']);return result
