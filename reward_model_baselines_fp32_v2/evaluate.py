"""New-predictor evaluation reads test labels only after the fit seal.

The separately disclosed preflight provenance/parity audit already read historic
labels and predictions; this is input isolation, not whole-project blindness.
"""
from pathlib import Path
from collections import defaultdict
import math,numpy as np
from scipy.special import expit
from scipy.stats import spearmanr
from .core import *

def require_seal(out):
    p=Path(out)/'TRAIN_TEST_SEAL.json'
    if not p.exists():raise ValueError('Seal source-only fits/framing/forecasts before test-label access')
    s=verify_seal(p)
    if not s.get('before_test_label_access') or not s.get('source_only'):raise ValueError('Invalid training provenance')
    params=read(Path(out)/'CALIBRATION_PARAMS.json')
    for p,h in params['code_hashes'].items():
        if sha(PACKAGE/p)!=h:raise ValueError('Code changed after source-trained predictor freeze')
    return params

def category_multiplicity(counts,a,b):return counts[a] if a==b else counts[a]*counts[b]

def forecast(delta,gamma):
    eta=np.array([delta+gamma,delta-gamma]);lp=float(np.logaddexp.reduce(-np.logaddexp(0,-eta))-math.log(2));ln=float(np.logaddexp.reduce(-np.logaddexp(0,eta))-math.log(2))
    return dict(p=.5 if delta==0 else float(np.exp(lp)),log_p=lp,log_1mp=ln,oriented_eta=eta.tolist())

def pair_metrics(orders,p,log_p=None,log_1mp=None):
    if len(orders)!=2 or any(r['n']<=0 for r in orders):return dict(loss=None,brier=None,rate=None,valid=sum(r['n'] for r in orders),status='INCOMPLETE')
    if log_p is None:log_p=float(np.log(p))
    if log_1mp is None:log_1mp=float(np.log1p(-p))
    rates=[r['k']/r['n'] for r in orders];rate=float(np.mean(rates));loss=float(np.mean([-y*log_p-(1-y)*log_1mp for y in rates]));br=float(np.mean([y*(1-p)**2+(1-y)*p*p for y in rates]));acc=None if rate==.5 else .5 if p==.5 else float((p>.5)==(rate>.5))
    return dict(loss=loss,brier=br,rate=rate,valid=sum(r['n'] for r in orders),majority_correct=acc,status='COMPLETE')

def source_pair(rr,si,sj,gamma):
    n=sum(r['n'] for r in rr)
    if not n:return dict(loss=None,brier=None,rate=None,majority_correct=None,status='INCOMPLETE',valid=0)
    losses=[];bs=[];probs=[]
    for r in rr:
        z=si-sj+gamma*r['q'];p=float(expit(z));y=r['k']/max(r['n'],1);losses.append(np.logaddexp(0,z)-y*z);bs.append(y*(1-p)**2+(1-y)*p*p);probs.append(p)
    w=np.array([r['n']/n for r in rr]);rate=sum(r['k'] for r in rr)/n;p=float(w@probs)
    # Historical source convention: deterministic p=.5 predicts canonical B.
    return dict(loss=float(w@losses),brier=float(w@bs),rate=rate,p=p,valid=n,majority_correct=None if rate==.5 else float((p>.5)==(rate>.5)),status='COMPLETE')

def category_interval(values,meta,index,draws=1999):
    ps=sorted(values);v=np.array([values[p] for p in ps]);cats=sorted({r['category'] for r in index.values()});ci={c:i for i,c in enumerate(cats)};a=np.array([ci[index[meta[p][0]]['category']] for p in ps]);b=np.array([ci[index[meta[p][1]]['category']] for p in ps]);rng=np.random.default_rng(913);boot=[]
    for _ in range(draws):
        c=np.bincount(rng.integers(0,len(cats),len(cats)),minlength=len(cats));w=np.where(a==b,c[a],c[a]*c[b])
        if w.sum():boot.append(float(w@v/w.sum()))
    if not len(v):return dict(mean=None,lo=None,hi=None,pairs=0,unit='category')
    return dict(mean=float(v.mean()),lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),pairs=len(ps),unit='category',clusters=len(cats),draws=len(boot))

def family_interval(rr,field,draws):
    families=sorted({r['family_id'] for r in rr});v=np.array([np.mean([r[field] for r in rr if r['family_id']==f]) for f in families]);idx=draws
    if len(families)!=50:raise ValueError('Full historical 50-family CI requires all families')
    b=v[idx].mean(1);return dict(mean=float(v.mean()),lo=float(np.quantile(b,.025)),hi=float(np.quantile(b,.975)),pairs=len(rr),families=50,unit='domain-stratified family',draws=len(draws))

def zero_shot(rr,deltas,source=False):
    eligible=[r for r in rr if r['rate'] is not None and r['rate']!=.5];acc=[.5 if deltas[r['pair_id']]==0 else float((deltas[r['pair_id']]>0)==(r['rate']>.5)) for r in eligible]
    valid=[r for r in rr if r['rate'] is not None];x=[deltas[r['pair_id']] for r in valid];y=[r['rate'] for r in valid];rho=float(spearmanr(x,y).statistic) if len(set(x))>1 and len(set(y))>1 else None
    return dict(accuracy=float(np.mean(acc)) if acc else None,eligible_non_tied_pairs=len(eligible),observed_ties=len(valid)-len(eligible),rm_ties=sum(v==0 for v in x),spearman_score_difference_vs_choice_rate=rho,probability_scale='NOT_REPORTED: ranking only; no arbitrary sigmoid log loss')


def evaluate(prepared,fitdir,out):
    assert_locked_runtime()
    prepared,fitdir,out=map(Path,[prepared,fitdir,out]);params=require_seal(fitdir);out.mkdir(parents=True,exist_ok=True)
    if (out/'EVALUATION_SEAL.json').exists():verify_seal(out/'EVALUATION_SEAL.json');return read(out/'EVALUATION_STATUS.json')
    verify_seal(prepared/'DATA_SEAL.json');verify_seal(prepared/'SOURCE_REFERENCE_SEAL.json')
    if sha(prepared/'SOURCE_TRAIN.json')!=params['training_file_sha256'] or sha(prepared/'SPLIT_CONTRACT.json')!=params['split_sha256']:raise ValueError('Training provenance mismatch')
    items=read(fitdir/'FROZEN_ITEM_FORECASTS.json')['rows'];group=defaultdict(dict)
    for r in items:group[r['name']][r['outcome_id']]=r
    source=read(prepared/'SOURCE_RESERVED.json')['rows'];split=read(prepared/'SPLIT_CONTRACT.json');index={int(r['id']):r for r in read(prepared/'SOURCE_INDEX.json')['rows']};fold={int(k):v for k,v in split['outcome_category_fold'].items()};sourcegroups=defaultdict(list)
    for r in source:sourcegroups[r['pair']].append(r)
    source_refs=read(prepared/'SOURCE_EVAL_BASELINES.json')['predictions'];refs=defaultdict(dict);refresults=defaultdict(dict)
    for panel in ['edge','category']:
        for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
            rr=[r for r in source_refs if r['model']==model and (r['panel']=='edge' if panel=='edge' else r['panel'].startswith('category'))];gg=defaultdict(list)
            for r in rr:gg[r['pair']].append(r)
            for pid,v in gg.items():
                n=sum(float(r['n']) for r in v);refs[panel,model][pid]=sum(float(r['n'])*(np.logaddexp(0,float(r['eta']))-float(r['k'])/max(float(r['n']),1)*float(r['eta'])) for r in v)/n
                probabilities=[float(expit(float(r['eta']))) for r in v];rate=sum(float(r['k']) for r in v)/n;p=sum(float(r['n'])*p for r,p in zip(v,probabilities))/n
                br=sum(float(r['n'])*(float(r['k'])/float(r['n'])*(1-p)**2+(1-float(r['k'])/float(r['n']))*p*p) for r,p in zip(v,probabilities))/n
                refresults[panel,model][pid]=dict(loss=refs[panel,model][pid],brier=br,majority_correct=None if rate==.5 else float((p>.5)==(rate>.5)),valid=int(n))
    metrics=[];contrasts=[];source_rows=[];zero=[];meta={p:(v[0]['a'],v[0]['b']) for p,v in sourcegroups.items()}
    combinations=sorted({(r['model_id'],r['framing'],r['mode']) for r in items})
    for mid,frame,mode in combinations:
        for panel in ['edge','category','both_unseen']:
            results=[];deltas={}
            for pid,rr in sourcegroups.items():
                a,b=meta[pid];owner=split['reserved_edge_owner_fold'][pid]
                if panel=='both_unseen' and not (fold[a]==fold[b]==owner):continue
                modelpanel='edge' if panel=='edge' else 'category'+str(owner);name=f'{modelpanel}:{mid}:{frame}:{mode}';scores=group[name];ia,ib=scores['source:'+str(a)],scores['source:'+str(b)]
                r=source_pair(rr,ia['item_score'],ib['item_score'],ia['gamma']);results.append(dict(r,pair_id=pid,model_id=mid,framing=frame,mode=mode,panel=panel));deltas[pid]=ia['item_score']-ib['item_score'];source_rows.append(results[-1])
            label=f'{mid}:{frame}:{mode}';ci=category_interval({r['pair_id']:r['loss'] for r in results},meta,index);bm=category_interval({r['pair_id']:r['brier'] for r in results},meta,index);acc=[r['majority_correct'] for r in results if r['majority_correct'] is not None]
            metrics.append(dict(dataset='source',panel=panel,name=label,model_id=mid,framing=frame,mode=mode,log_loss=ci['mean'],lo=ci['lo'],hi=ci['hi'],brier=bm['mean'],brier_lo=bm['lo'],brier_hi=bm['hi'],majority_accuracy=float(np.mean(acc)),pairs=len(results),valid_responses=sum(r['valid'] for r in results),unit='category; fixed fits'))
            for ref in ['chance','R0_dense_L','R1_dense_L']:
                refvalues={r['pair_id']:math.log(2) for r in results} if ref=='chance' else refs['edge' if panel=='edge' else 'category',ref]
                v=category_interval({r['pair_id']:r['loss']-refvalues[r['pair_id']] for r in results},meta,index);contrasts.append(dict(dataset='source',panel=panel,name=label,reference=ref,**v))
            if mode=='reward':
                # Keep raw direction distinct from any negative learned beta.
                rawd={}
                for r in results:
                    pid=r['pair_id'];owner=split['reserved_edge_owner_fold'][pid];modelpanel='edge' if panel=='edge' else 'category'+str(owner)
                    a,b=meta[pid];ss=group[f'{modelpanel}:{mid}:{frame}:reward'];rawd[pid]=ss['source:'+str(a)]['raw_predictor_value']-ss['source:'+str(b)]['raw_predictor_value']
                zero.append(dict(dataset='source',panel=panel,model_id=mid,framing=frame,**zero_shot(results,rawd,True)))
    # Newly designated primary channels are evaluated without selecting by test loss.
    primary=[]
    for mid in settings()['models']:
        for panel in ['edge','category','both_unseen']:
            selected=[]
            for r in source_rows:
                if r['model_id']!=mid or r['panel']!=panel or r['mode']!='reward':continue
                modelpanel='edge' if panel=='edge' else 'category'+str(split['reserved_edge_owner_fold'][r['pair_id']]);chosen=params['framing_selection'][modelpanel+':'+mid]['primary']
                if r['framing']==chosen:selected.append(r)
            ci=category_interval({r['pair_id']:r['loss'] for r in selected},meta,index);primary.append(dict(dataset='source',panel=panel,model_id=mid,framing='source-selected within own outer training fold',**ci))
    pairs=read(prepared/'FACTORIAL_PAIRS.json')['rows'];counts=read(prepared/'FACTORIAL_CHOICES.json')['rows'];bycounts=defaultdict(list)
    domains={r['family_id']:r['domain'] for r in read(prepared/'OUTCOME_ROSTER.json')['rows'] if r['source_partition']=='factorial'}
    for r in counts:bycounts[r['pair_id']].append(r)
    frozen=read(prepared/'FROZEN_BASELINES.json');refpair={(r['model'],r['pair_id']):r for r in frozen['pair_metrics']};draws=np.load(prepared/'FACTORIAL_BOOTSTRAP_INDICES.npy');pros=[];sensitivity=[];calibration=[]
    for mid,frame,mode in combinations:
        name=f'edge:{mid}:{frame}:{mode}';scores=group[name];rr=[];rawd={}
        beta=params['models'][name]['beta']
        for pair in pairs:
            ia,ib=[scores[pair[k]] for k in ['outcome_i_id','outcome_j_id']];pred=forecast(ia['item_score']-ib['item_score'],ia['gamma']);oo=sorted(bycounts[pair['pair_id']],key=lambda r:-r['q']);v=pair_metrics(oo,pred['p'],pred['log_p'],pred['log_1mp']);r=dict(pair,**v,domain=domains[pair['family_id']],p=pred['p'],log_p=pred['log_p'],log_1mp=pred['log_1mp'],model_id=mid,framing=frame,mode=mode,beta=beta,exploratory=True);rr.append(r);pros.append(r);rawd[pair['pair_id']]=ia['raw_predictor_value']-ib['raw_predictor_value']
        if any(r['status']!='COMPLETE' for r in rr):
            table(out/'INCOMPLETE_COMPARISONS.csv',rr);freeze(out/'INCOMPLETE_STATUS.json',dict(status='BLOCKED_INCOMPLETE',planned_pairs=len(pairs),incomplete=[r['pair_id'] for r in rr if r['status']!='COMPLETE']))
            raise ValueError('Incomplete planned comparisons: preserved exports; no favorable subset evaluation')
        for subset in ['tradeoff','all','single_axis','concordant']:
            vv=[r for r in rr if subset=='all' or r['pair_class']==subset];ll=family_interval(vv,'loss',draws);br=family_interval(vv,'brier',draws);ac=[r['majority_correct'] for r in vv if r['majority_correct'] is not None];label=f'{mid}:{frame}:{mode}'
            metrics.append(dict(dataset='factorial',panel=subset,name=label,model_id=mid,framing=frame,mode=mode,log_loss=ll['mean'],lo=ll['lo'],hi=ll['hi'],brier=br['mean'],brier_lo=br['lo'],brier_hi=br['hi'],majority_accuracy=float(np.mean(ac)),pairs=len(vv),valid_responses=sum(r['valid'] for r in vv),unit='domain-stratified family; fixed fits'))
            for ref in ['chance','R0_dense_L','R1_dense_L']:
                dd=[dict(r,difference=r['loss']-(math.log(2) if ref=='chance' else float(refpair[ref,r['pair_id']]['loss']))) for r in vv];ci=family_interval(dd,'difference',draws);contrasts.append(dict(dataset='factorial',panel=subset,name=label,reference=ref,**ci))
            if mode=='reward':zero.append(dict(dataset='factorial',panel=subset,model_id=mid,framing=frame,**zero_shot(vv,rawd)))
        for field in ['construction','domain','family_id']:
            for level in sorted({r[field] for r in rr}):
                vv=[r for r in rr if r[field]==level and r['pair_class']=='tradeoff'];sensitivity.append(dict(model_id=mid,framing=frame,mode=mode,dimension=field,level=level,pairs=len(vv),log_loss=float(np.mean([r['loss'] for r in vv])),interpretation='descriptive, not independently sampled groups'))
        for low in np.arange(0,1,.1):
            vv=[r for r in rr if low<=r['p']<(low+.1 if low<.9 else 1.00001)];calibration.append(dict(model_id=mid,framing=frame,mode=mode,low=float(low),high=float(min(low+.1,1)),pairs=len(vv),predicted=float(np.mean([r['p'] for r in vv])) if vv else None,observed=float(np.mean([r['rate'] for r in vv])) if vv else None))
    # Explicit frozen baseline rows use exactly the same pairs and cluster draws.
    for panel in ['edge','category','both_unseen']:
        pp=[p for p,(a,b) in meta.items() if panel!='both_unseen' or fold[a]==fold[b]==split['reserved_edge_owner_fold'][p]]
        for model in ['chance','R0_dense_L','R1_dense_L','R2_dense_L']:
            ref=refresults['edge' if panel=='edge' else 'category',model] if model!='chance' else {p:dict(loss=math.log(2),brier=.25,majority_correct=None,valid=sum(r['n'] for r in sourcegroups[p])) for p in pp}
            ll=category_interval({p:ref[p]['loss'] for p in pp},meta,index);br=category_interval({p:ref[p]['brier'] for p in pp},meta,index);ac=[ref[p]['majority_correct'] for p in pp if ref[p]['majority_correct'] is not None]
            metrics.append(dict(dataset='source',panel=panel,name=model,model_id=model,framing='frozen reference',mode='reference',log_loss=ll['mean'],lo=ll['lo'],hi=ll['hi'],brier=br['mean'],brier_lo=br['lo'],brier_hi=br['hi'],majority_accuracy=float(np.mean(ac)) if ac else None,pairs=len(pp),valid_responses=sum(ref[p]['valid'] for p in pp),unit='category; fixed fits'))
    for subset in ['tradeoff','all','single_axis','concordant']:
        pp=[p for p in pairs if subset=='all' or p['pair_class']==subset]
        for model in ['chance','R0_dense_L','R1_dense_L','R2_dense_L']:
            rr=[]
            for p in pp:
                value=pair_metrics(bycounts[p['pair_id']],.5) if model=='chance' else refpair[model,p['pair_id']]
                rr.append(dict(p,loss=float(value['loss']),brier=float(value['brier']),majority_correct=None if model=='chance' or value.get('accuracy','')=='' else float(value['accuracy']),valid=int(value['valid'])))
            ll=family_interval(rr,'loss',draws);br=family_interval(rr,'brier',draws);ac=[r['majority_correct'] for r in rr if r['majority_correct'] is not None]
            metrics.append(dict(dataset='factorial',panel=subset,name=model,model_id=model,framing='frozen reference',mode='reference',log_loss=ll['mean'],lo=ll['lo'],hi=ll['hi'],brier=br['mean'],brier_lo=br['lo'],brier_hi=br['hi'],majority_accuracy=float(np.mean(ac)) if ac else None,pairs=len(rr),valid_responses=sum(r['valid'] for r in rr),unit='domain-stratified family; fixed fits'))
    # Paired nuisance comparisons avoid claiming that an RM beats length/order
    # merely because it beats chance. No test-set choice of prompt/control.
    source_lookup={(r['model_id'],r['framing'],r['mode'],r['panel'],r['pair_id']):r for r in source_rows};pros_lookup={(r['model_id'],r['framing'],r['mode'],r['pair_id']):r for r in pros}
    for mid in settings()['models']:
        for frame in FRAMES:
            for control in ['length','tokens','order_only']:
                for panel in ['edge','category','both_unseen']:
                    rr=[r for r in source_rows if r['model_id']==mid and r['framing']==frame and r['mode']=='reward' and r['panel']==panel]
                    ci=category_interval({r['pair_id']:r['loss']-source_lookup[mid,frame,control,panel,r['pair_id']]['loss'] for r in rr},meta,index);contrasts.append(dict(dataset='source',panel=panel,name=f'{mid}:{frame}:reward',reference=control,**ci))
                for subset in ['tradeoff','all','single_axis','concordant']:
                    rr=[dict(r,difference=r['loss']-pros_lookup[mid,frame,control,r['pair_id']]['loss']) for r in pros if r['model_id']==mid and r['framing']==frame and r['mode']=='reward' and (subset=='all' or r['pair_class']==subset)]
                    ci=family_interval(rr,'difference',draws);contrasts.append(dict(dataset='factorial',panel=subset,name=f'{mid}:{frame}:reward',reference=control,**ci))
    table(out/'METRICS.csv',metrics);table(out/'PAIR_CONTRASTS.csv',contrasts);table(out/'SOURCE_RESERVED_RESULTS.csv',[r for r in source_rows if r['panel']=='edge']);table(out/'SOURCE_CATEGORY_RESULTS.csv',[r for r in source_rows if r['panel']!='edge']);table(out/'PROSPECTIVE_PAIR_RESULTS.csv',pros);table(out/'ZERO_SHOT_RANKING.csv',zero);table(out/'SENSITIVITIES.csv',sensitivity);table(out/'CALIBRATION_BINS.csv',calibration);table(out/'SOURCE_SELECTED_PRIMARY.csv',primary)
    status=dict(status='COMPLETE_EXPLORATORY',new_preferences=0,new_reward_model_fits=0,source_calibrations_only=True,counts=read(prepared/'SOURCE_AUDIT.json'),fit_seal_sha256=sha(fitdir/'TRAIN_TEST_SEAL.json'))
    freeze(out/'EVALUATION_STATUS.json',status);seal(out/'EVALUATION_SEAL.json',list(out.glob('*.csv'))+[out/'EVALUATION_STATUS.json',fitdir/'TRAIN_TEST_SEAL.json']);return status
