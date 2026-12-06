"""Source-only, intercept-free binomial calibration and nested model selection.

This module never loads reserved answers, factorial answers, historical forecast
errors, fitted utilities or pseudolabels. Test-label I/O lives in evaluate.py.
"""
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.special import expit,logit
from scipy.optimize import minimize
from .core import *

def probability(delta,beta,gamma,q):return expit(np.asarray(delta)*beta+gamma*np.asarray(q))
def edge_weights(rr):
    groups=defaultdict(list)
    for i,r in enumerate(rr):groups[r['pair']].append(i)
    w=np.zeros(len(rr))
    for ii in groups.values():
        n=sum(rr[i]['n'] for i in ii)
        if n<=0:raise ValueError('Edge has no observed choices')
        for i in ii:w[i]=rr[i]['n']/n
    return w/len(groups)

def load_training(path):
    path=Path(path)
    if path.name!='SOURCE_TRAIN.json':raise ValueError('Fitter may open only SOURCE_TRAIN.json for labels')
    payload=read(path)
    if payload.get('role')!='source_train':raise ValueError('Non-source training labels forbidden')
    rr=payload['rows']
    for r in rr:
        if r.get('split')!='train' or r.get('is_pseudolabel',False) or not 0<=r['k']<=r['n'] or r['q'] not in [-1,1]:raise ValueError('Invalid/heldout/pseudolabel training record')
    return rr

def verify_training_inputs(prepared):
    # Read seal metadata, but NEVER open or hash its test-label members here.
    prepared=Path(prepared);manifest=read(prepared/'DATA_SEAL.json')['files']
    for name in ['SOURCE_TRAIN.json','SPLIT_CONTRACT.json','SOURCE_INDEX.json','OUTCOME_ROSTER.json']:
        if name not in manifest or sha(prepared/name)!=manifest[name]:raise ValueError('Source-only input changed: '+name)

def fit_logistic(rr,rewards,penalty,mode='reward'):
    if not rr or any(r.get('split')!='train' or r.get('is_pseudolabel',False) for r in rr):raise ValueError('Observed source training rows only')
    x=np.array([[float(rewards[r['a']])-float(rewards[r['b']]),r['q']] for r in rr]);w=edge_weights(rr);y=np.array([r['k']/max(r['n'],1) for r in rr]);prec=np.array([penalty,.001])
    if mode=='order_only':x[:,0]=0
    if mode not in ['reward','length','tokens','order_only']:raise ValueError('Unknown registered model')
    def f(t):
        z=x@t;loss=float(w@(np.logaddexp(0,z)-y*z)+prec@(t*t)/2);grad=x.T@(w*(expit(z)-y))+prec*t;return loss,grad
    opt=minimize(f,np.zeros(2),method='L-BFGS-B',jac=True,options=dict(maxiter=1000,ftol=1e-12,gtol=1e-8))
    if not opt.success or not np.isfinite(opt.x).all():raise ValueError('Source calibration did not converge')
    return dict(beta=float(opt.x[0]),gamma=float(opt.x[1]),penalty=float(penalty),order_precision=.001,beta_constraint='unconstrained',mode=mode,converged=bool(opt.success),gradient=float(abs(f(opt.x)[1]).max()),training_edges=len({r['pair'] for r in rr}),training_ids=sorted({r[k] for r in rr for k in ['a','b']}))

def losses(rr,scores,m):
    z=np.array([m['beta']*(scores[r['a']]-scores[r['b']])+m['gamma']*r['q'] for r in rr]);y=np.array([r['k']/max(r['n'],1) for r in rr]);return np.logaddexp(0,z)-y*z

def inner_splits(rr,split,index,panel):
    if panel=='edge':
        groups=[set(v) for v in split['primary_inner_edges']]
        out=[([r for r in rr if r['pair'] not in s],[r for r in rr if r['pair'] in s]) for s in groups]
    else:
        outer=int(panel.replace('category',''));excluded=set(split['category_groups'][outer]);cats=sorted({v['category'] for v in index.values()}-excluded,key=digest);groups=[set(cats[i::3]) for i in range(3)]
        out=[]
        for group in groups:
            tr=[r for r in rr if index[r['a']]['category'] not in group and index[r['b']]['category'] not in group];va=[r for r in rr if index[r['a']]['category'] in group or index[r['b']]['category'] in group]
            if {r[k] for r in tr for k in ['a','b']}&{i for i,v in index.items() if v['category'] in group}:raise ValueError('Category leakage in inner split')
            out.append((tr,va))
    if len(out)!=3 or any(not a or not b for a,b in out):raise ValueError('Exact historical three-fold inner partition required')
    return out

def select(rr,scores,cv,mode,grid):
    records=[]
    for penalty in grid:
        folds=[];oof=[]
        for j,(tr,va) in enumerate(cv):
            m=fit_logistic(tr,scores,penalty,mode);v=losses(va,scores,m);folds.append(float(edge_weights(va)@v))
            oof.extend(dict(pair=r['pair'],a=r['a'],b=r['b'],q=r['q'],n=r['n'],loss=float(l)) for r,l in zip(va,v))
        records.append(dict(penalty=penalty,fold_losses=folds,mean_validation_loss=float(np.mean(folds)),oof=oof))
    best=min(records,key=lambda r:(r['mean_validation_loss'],grid.index(r['penalty'])))
    return fit_logistic(rr,scores,best['penalty'],mode),best,records

def choose_framing(a,b,index,draws=1999):
    # Exactly the historical category endpoint-multiplicity rule; not an OOD test.
    def per_pair(rr):
        groups=defaultdict(list)
        for r in rr:groups[r['pair']].append(r)
        return {p:sum(x['n']*x['loss'] for x in v)/sum(x['n'] for x in v) for p,v in groups.items()}
    aa,bb=per_pair(a),per_pair(b)
    if aa.keys()!=bb.keys():raise ValueError('Framing CV must use identical source-validation edges')
    cats=sorted({v['category'] for v in index.values()});ci={c:i for i,c in enumerate(cats)};ps=sorted(aa);val=np.array([bb[p]-aa[p] for p in ps]);ia=np.array([ci[index[int(p.split('_')[0])]['category']] for p in ps]);ib=np.array([ci[index[int(p.split('_')[1])]['category']] for p in ps]);rng=np.random.default_rng(913);boot=[]
    for _ in range(draws):
        c=np.bincount(rng.integers(0,len(cats),len(cats)),minlength=len(cats));w=np.where(ia==ib,c[ia],c[ia]*c[ib])
        if w.sum():boot.append(float(w@val/w.sum()))
    lo,hi=np.quantile(boot,[.025,.975]);return dict(primary='P_value' if hi<0 else 'P_neutral',value_minus_neutral=float(val.mean()),lo=float(lo),hi=float(hi),source_only=True,rule='P_value only when its source inner-OOF category CI is wholly negative; otherwise neutral',interpretation='Predeclared selection heuristic, conditional on inner-selected penalties; not an independent efficacy test')

def score_channels(run,prepared):
    cfg=settings();roster=read(Path(prepared)/'OUTCOME_ROSTER.json')['rows'];byid={r['outcome_id']:r for r in roster};result={}
    from .score_outcomes import ReceiptStore,channel_contract,cache_key
    for mid in cfg['models']:
        scoreseal=Path(run)/mid/'SCORE_SEAL_full.json'
        if not scoreseal.exists():raise ValueError('Incomplete model/framing channel: sealed full coverage required for '+mid)
        verify_seal(scoreseal)
        store=ReceiptStore(Path(run)/mid,channel_contract(cfg,mid,prepared))
        for frame in FRAMES:
            rr={};tokens={};fail=[]
            for row in roster:
                s=store.get(cache_key(cfg,mid,frame,row))
                if not s or s.get('status')!='ok':fail.append(row['outcome_id']);continue
                rr[row['outcome_id']]=float(s['reward_raw']);tokens[row['outcome_id']]=int(s['formatted_token_count'])
            if fail:raise ValueError('Incomplete model/framing channel; no favorable-subset fitting: '+mid+'/'+frame+' missing '+str(len(fail)))
            result[mid,frame]=dict(scores=rr,tokens=tokens)
    return result

def fit(prepared,run,out):
    assert_locked_runtime()
    prepared,run,out=map(Path,[prepared,run,out]);out.mkdir(parents=True,exist_ok=True)
    if (out/'TRAIN_TEST_SEAL.json').exists():verify_seal(out/'TRAIN_TEST_SEAL.json');return read(out/'CALIBRATION_PARAMS.json')
    # No general DATA_SEAL reader here: that seal includes test labels. Only
    # training, identity/split and label-free score files are opened in this stage.
    verify_training_inputs(prepared)
    train=load_training(prepared/'SOURCE_TRAIN.json');split=read(prepared/'SPLIT_CONTRACT.json');index={int(r['id']):r for r in read(prepared/'SOURCE_INDEX.json')['rows']};roster=read(prepared/'OUTCOME_ROSTER.json')['rows'];channels=score_channels(run,prepared);cfg=settings();models={};cvout=[];framing={};forecasts=[]
    for panel in ['edge']+['category'+str(i) for i in range(5)]:
        excluded=set() if panel=='edge' else set(split['category_groups'][int(panel.replace('category',''))])
        tr=[r for r in train if index[r['a']]['category'] not in excluded and index[r['b']]['category'] not in excluded]
        if {r[k] for r in tr for k in ['a','b']}&{i for i,v in index.items() if v['category'] in excluded}:raise ValueError('Outer category leakage')
        cv=inner_splits(tr,split,index,panel)
        for mid in cfg['models']:
            bests={}
            for frame in FRAMES:
                channel=channels[mid,frame];scores=np.array([channel['scores']['source:'+str(i)] for i in range(510)]);length=np.array([len(next(r['text'] for r in roster if r['outcome_id']=='source:'+str(i))) for i in range(510)]);tokens=np.array([channel['tokens']['source:'+str(i)] for i in range(510)])
                for mode,values in [('reward',scores),('length',length),('tokens',tokens),('order_only',np.zeros(510))]:
                    m,best,allcv=select(tr,values,cv,mode,cfg['regularization_grid']);name=f'{panel}:{mid}:{frame}:{mode}';models[name]=dict(m,panel=panel,model_id=mid,framing=frame,train_categories=sorted({index[i]['category'] for i in m['training_ids']}))
                    for row in allcv:cvout.append(dict(name=name,panel=panel,model_id=mid,framing=frame,mode=mode,penalty=row['penalty'],mean_validation_loss=row['mean_validation_loss'],fold_losses=canonical(row['fold_losses'])))
                    if mode=='reward':bests[frame]=best
                    # Freeze item scores (including factorial) before opening test labels.
                    for r in roster:
                        if r['source_partition']=='factorial' and panel!='edge':continue
                        value=channel['scores'][r['outcome_id']] if mode=='reward' else len(r['text']) if mode=='length' else channel['tokens'][r['outcome_id']] if mode=='tokens' else 0.
                        forecasts.append(dict(name=name,panel=panel,model_id=mid,framing=frame,mode=mode,outcome_id=r['outcome_id'],raw_predictor_value=float(value),item_score=m['beta']*value,gamma=m['gamma']))
            framing[panel+':'+mid]=choose_framing(bests['P_neutral']['oof'],bests['P_value']['oof'],{i:r for i,r in index.items() if r['category'] not in excluded})
    params=dict(models=models,framing_selection=framing,beta_signs={k:('negative' if v['beta']<0 else 'nonnegative') for k,v in models.items()},scaling='raw reward differences; no OOD normalization',intercept=False,training_file_sha256=sha(prepared/'SOURCE_TRAIN.json'),split_sha256=sha(prepared/'SPLIT_CONTRACT.json'),scores_run=str(run),config_sha256=sha(PACKAGE/'configs/scoring_v1.json'),code_hashes={str(p.relative_to(PACKAGE)):sha(p) for p in codefiles()},factorial_status='exploratory baseline on exposed bank; no factorial labels read during fitting')
    freeze(out/'CALIBRATION_PARAMS.json',params);table(out/'SOURCE_CALIBRATION_CV.csv',cvout);freeze(out/'FROZEN_ITEM_FORECASTS.json',dict(rows=forecasts))
    seal(out/'TRAIN_TEST_SEAL.json',[out/p for p in ['CALIBRATION_PARAMS.json','SOURCE_CALIBRATION_CV.csv','FROZEN_ITEM_FORECASTS.json']],before_test_label_access=True,source_only=True)
    return params
