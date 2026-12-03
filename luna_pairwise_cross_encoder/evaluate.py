"""Only this stage opens reserved/factorial answers, after the prediction seal."""
from pathlib import Path
from collections import defaultdict
import math
import numpy as np
from .core import *
from .freeze import probability_record

def score_edge(edge,pred):
    loss=0.;brier=0.;n=0;k=0;predicted_count=0.;entropy=0.;confidence=0.
    for c in edge['cells']:
        v=pred['q_plus' if c['q']==1 else 'q_minus'];p=v['p']
        if not all(np.isfinite(v[x]) for x in ['p','log_p','log_1mp']) or not 0<=p<=1:raise ValueError('Nonfinite/invalid sealed prediction')
        loss-=c['k']*v['log_p']+(c['n']-c['k'])*v['log_1mp'];brier+=c['k']*(1-p)**2+(c['n']-c['k'])*p*p;n+=c['n'];k+=c['k'];predicted_count+=c['n']*p
        entropy+=c['n']*(-p*v['log_p']-(1-p)*v['log_1mp']);confidence+=c['n']*max(p,1-p)
    if n<=0:raise ValueError('No valid judgments')
    pm=predicted_count/n
    return dict(pair_id=edge['pair_id'],nll_sum=loss,brier_sum=brier,n_valid=n,loss=loss/n,brier=brier/n,observed=k/n,predicted=pm,majority_correct=None if 2*k==n else .5 if pm==.5 else float((pm>.5)==(2*k>n)),entropy=entropy/n,confidence=confidence/n,**{k:edge[k] for k in ['family_id','domain','construction','pair_class'] if k in edge})

def aggregate(rr):
    n=sum(r['n_valid'] for r in rr);resolved=[r['majority_correct'] for r in rr if r['majority_correct'] is not None]
    if n<=0:raise ValueError('Empty analysis population')
    return dict(log_loss=sum(r['nll_sum'] for r in rr)/n,brier=sum(r['brier_sum'] for r in rr)/n,valid_responses=n,pairs=len(rr),majority_accuracy=float(np.mean(resolved)) if resolved else None,resolved_pairs=len(resolved),tied_pairs=len(rr)-len(resolved),mean_entropy=sum(r['entropy']*r['n_valid'] for r in rr)/n,mean_confidence=sum(r['confidence']*r['n_valid'] for r in rr)/n)

def family_draws(rr,draws,field='nll_sum'):
    families=sorted({r['family_id'] for r in rr})
    if families!=['S'+str(i).zfill(2) for i in range(1,51)]:raise ValueError('All50 original family keys required')
    numerator=np.array([sum(r[field] for r in rr if r['family_id']==f) for f in families]);denominator=np.array([sum(r['n_valid'] for r in rr if r['family_id']==f) for f in families])
    return numerator[draws].sum(1)/denominator[draws].sum(1)

def category_draws(rr,identities,index,draws=1999):
    cats=sorted({r['category'] for r in index.values() if r['source_partition']=='source'});ci={c:i for i,c in enumerate(cats)};rng=np.random.default_rng(913);ids=[r['pair_id'] for r in rr];a=np.array([ci[index[identities[p]['a']]['category']] for p in ids]);b=np.array([ci[index[identities[p]['b']]['category']] for p in ids]);v=np.array([r['nll_sum'] for r in rr]);n=np.array([r['n_valid'] for r in rr]);result=[]
    for _ in range(draws):
        c=np.bincount(rng.integers(0,len(cats),len(cats)),minlength=len(cats));w=np.where(a==b,c[a],c[a]*c[b])
        if w@n>0:result.append(float(w@v/(w@n)))
    return np.array(result)

def interval(v):return dict(lo=float(np.quantile(v,.025)),hi=float(np.quantile(v,.975)))

def evaluate(prepared,run):
    prepared,run=map(Path,[prepared,run]);verify_seal(run/'predictions/PREDICTION_SEAL.json');assert_code(read(run/'predictions/COVERAGE.json')['code_hashes']);verify_seal(prepared/'INPUT_SEAL.json')
    out=run/'evaluation'
    if (out/'EVALUATION_SEAL.json').exists():verify_seal(out/'EVALUATION_SEAL.json');return read(out/'STATUS.json')
    if out.exists() and any(out.iterdir()):raise ValueError('Partial evaluation exists; preserve it and document a new analysis attempt')
    index={r['outcome_id']:r for r in read(prepared/'identity/outcomes.json')['rows']};reserved=read(prepared/'targets/reserved.json')['rows'];factorial=read(prepared/'targets/factorial.json')['rows'];rid={r['pair_id']:r for r in read(prepared/'identity/reserved_pairs.json')['rows']};targets={'known':{r['pair_id']:r for r in reserved},'category':{r['pair_id']:r for r in reserved},'factorial':{r['pair_id']:r for r in factorial}}
    draws=np.load(prepared/'targets/FACTORIAL_BOOTSTRAP_INDICES.npy');group=defaultdict(list);pairrows=[]
    for p in read(run/'predictions/FORECASTS.json')['rows']:
        row=score_edge(targets[p['population']][p['pair_id']],p);row.update(architecture=p['architecture'],seed=str(p['seed']),population=p['population']);group[p['architecture'],str(p['seed']),p['population']].append(row);pairrows.append(row)
    # Harmonized legacy baselines use their actual orientation-conditioned
    # probabilities on identical raw judgments, not historic marginal mean loss.
    base=read(prepared/'targets/FROZEN_BASELINES.json');oriented={(r['model'],r['pair_id'],r['display_order']):r for r in base['oriented']}
    for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
        for edge in factorial:
            pred={key:{k:float(oriented[model,edge['pair_id'],order][k]) for k in ['p','log_p','log_1mp']} for key,order in [('q_plus','i_first'),('q_minus','j_first')]};row=score_edge(edge,pred);row.update(architecture=model,seed='frozen',population='factorial');group[model,'frozen','factorial'].append(row);pairrows.append(row)
    sourcebase=read(prepared/'targets/SOURCE_EVAL_BASELINES.json')['predictions'];source_lookup={(r['panel'],r['model'],r['pair'],int(r['q'])):r for r in sourcebase}
    for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
        for pop,panel in [('known','edge'),('category','category')]:
            for edge in reserved:
                pred={}
                reference_panel='edge' if pop=='known' else 'category'+str(rid[edge['pair_id']]['owner_fold'])
                for q,key in [(1,'q_plus'),(-1,'q_minus')]:
                    rr=source_lookup[reference_panel,model,edge['pair_id'],q];pred[key]=probability_record(float(rr['eta']),0.)['q_plus']
                    cell=next(c for c in edge['cells'] if c['q']==q)
                    if int(float(rr['n']))!=cell['n'] or int(float(rr['k']))!=cell['k']:raise ValueError('Baseline source count/orientation mismatch')
                row=score_edge(edge,pred);row.update(architecture=model,seed='frozen',population=pop);group[model,'frozen',pop].append(row);pairrows.append(row)
    for pop,edges in [('known',reserved),('category',reserved),('factorial',factorial)]:
        pred=probability_record(0.,0.)
        for edge in edges:
            row=score_edge(edge,pred);row.update(architecture='chance',seed='fixed',population=pop);group['chance','fixed',pop].append(row);pairrows.append(row)
    metrics=[];bootstrap={};subgroups=[];calibration=[]
    for (arch,seed,pop),rr in group.items():
        subsets=['all','tradeoff','single_axis','concordant'] if pop=='factorial' else ['all','both_unseen','one_unseen'] if pop=='category' else ['all']
        for subset in subsets:
            vv=[r for r in rr if subset=='all' or r.get('pair_class')==subset or pop=='category' and subset=='both_unseen' and rid[r['pair_id']]['both_unseen'] or pop=='category' and subset=='one_unseen' and not rid[r['pair_id']]['both_unseen']]
            boot=family_draws(vv,draws) if pop=='factorial' else category_draws(vv,rid,index)
            key='|'.join([arch,seed,pop,subset]);bootstrap[key]=boot
            metrics.append(dict(architecture=arch,seed=seed,population=pop,subset=subset,**aggregate(vv),**interval(boot),uncertainty='fixed-fit domain-stratified family' if pop=='factorial' else 'fixed-fit category endpoint bootstrap'))
        if pop=='factorial' and seed in ['mean','frozen','fixed']:
            for dimension in ['construction','domain','pair_class']:
                for level in sorted({r[dimension] for r in rr}):
                    vv=[r for r in rr if r[dimension]==level];subgroups.append(dict(architecture=arch,seed=seed,dimension=dimension,level=level,**aggregate(vv),interpretation='descriptive, unadjusted'))
            for construction in sorted({r['construction'] for r in rr}):
                for kind in ['tradeoff','single_axis','concordant']:
                    vv=[r for r in rr if r['construction']==construction and r['pair_class']==kind]
                    subgroups.append(dict(architecture=arch,seed=seed,dimension='construction_by_contrast',level=construction+':'+kind,**aggregate(vv),interpretation='descriptive, unadjusted'))
            for low in np.arange(0,1,.1):
                vv=[r for r in rr if low<=r['predicted']<(low+.1 if low<.9 else 1.000001)]
                if vv:
                    n=sum(r['n_valid'] for r in vv);calibration.append(dict(architecture=arch,seed=seed,low=float(low),high=float(low+.1),pairs=len(vv),n_valid=n,predicted=sum(r['predicted']*r['n_valid'] for r in vv)/n,observed=sum(r['observed']*r['n_valid'] for r in vv)/n))
    contrasts=[]
    for subset in ['tradeoff','all','single_axis','concordant']:
        for first,second in [('cross','independent')]+[(a,b) for a in ['cross','independent'] for b in ['chance','R0_dense_L','R1_dense_L','R2_dense_L']]:
            sb='mean' if second in ['cross','independent'] else 'fixed' if second=='chance' else 'frozen';a=bootstrap['|'.join([first,'mean','factorial',subset])];b=bootstrap['|'.join([second,sb,'factorial',subset])];aa=next(r for r in metrics if (r['architecture'],r['seed'],r['population'],r['subset'])==(first,'mean','factorial',subset));bb=next(r for r in metrics if (r['architecture'],r['seed'],r['population'],r['subset'])==(second,sb,'factorial',subset));contrasts.append(dict(population='factorial',subset=subset,first=first,second=second,delta_log_loss=aa['log_loss']-bb['log_loss'],**interval(a-b),primary=first=='cross' and second=='independent' and subset=='tradeoff',bootstrap_draws=len(a)))
    out.mkdir(parents=True,exist_ok=True);table(out/'metrics.csv',metrics);table(out/'paired_contrasts.csv',contrasts);table(out/'pair_results.csv',pairrows);table(out/'subgroups.csv',subgroups);table(out/'calibration.csv',calibration)
    variability=[]
    for arch in ['independent','cross']:
        for pop in ['known','factorial']:
            for subset in (['all','tradeoff','single_axis','concordant'] if pop=='factorial' else ['all']):
                rr=[r for r in metrics if r['architecture']==arch and r['population']==pop and r['subset']==subset and r['seed'] in ['20261202','20261203','20261204']]
                if len(rr)!=3:raise ValueError('Incomplete seed variability population')
                for metric in ['log_loss','brier','majority_accuracy']:
                    values=np.array([r[metric] for r in rr],dtype=float)
                    variability.append(dict(architecture=arch,population=pop,subset=subset,metric=metric,seed_count=3,seed_mean=float(values.mean()),seed_std=float(values.std(ddof=1)),minimum=float(values.min()),maximum=float(values.max()),interpretation='Training seed variation; distinct from conditional fixed-fit family uncertainty'))
    table(out/'seed_variation.csv',variability)
    # Persist actual paired resampled estimates, not only percentile endpoints.
    np.savez_compressed(out/'bootstrap_draws.npz',**bootstrap)
    primary=next(r for r in contrasts if r['primary']);result=dict(status='COMPLETE_EXPLORATORY',primary=primary,metric='valid-judgment weighted conditional log loss; not historical equal-order marginal metric',historical_R1_marginal_logloss_preserved=.9191665500660627,prediction_seal=sha(run/'predictions/PREDICTION_SEAL.json'),code_hashes=code_hashes(),new_preferences=0)
    freeze(out/'STATUS.json',result);seal(out/'EVALUATION_SEAL.json',list(out.iterdir()));return result
