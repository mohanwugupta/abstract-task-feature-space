"""Nested original-choice evaluation; final reserved labels are scoring-only."""
import joblib
from scipy.special import expit,logit
from scipy.optimize import minimize_scalar
from .common import *
from .data import inputs,original,arrays,roster,validate_partition
from .engine import Transform,fit_linear,fit_neural,logits,metrics,loss,weights,scores

CACHE={}

def transform(rep,source,rr,dim,binary=False):
    ids=sorted({r[k] for r in rr for k in ('a','b')});key=digest([rep,ids,dim,binary]);path=ROOT/'transforms'/(key+'.joblib')
    if key not in CACHE:
        if path.exists():t=joblib.load(path)
        else:
            t=Transform('bow' if rep.endswith('bow') else 'dense',dim,binary).fit(source,ids);path.parent.mkdir(parents=True,exist_ok=True);joblib.dump(t,path);freeze(path.with_suffix('.json'),dict(**t.metadata(),artifact_sha256=sha(path)))
        t.validate_training(ids);CACHE[key]=(t,t.apply(source))
    return CACHE[key],str(path)

def configs(kind,reduced=False):
    if kind=='L':return [dict(dim=None,penalty=p) for p in ([.01,.1] if reduced else [.001,.01,.1])]
    return [dict(dim=d,width=w,penalty=p) for d,w in ([(16,16)] if reduced else [(16,16),(32,32),(64,64)]) for p in ([.01,.1] if reduced else [.001,.01])]

def inner(rr,mode,outer):
    plan=read(ROOT/'SPLIT_MANIFEST.json');out=[]
    if mode=='edge':
        for val in plan['primary_inner_edges']:
            s=set(val);out.append(([r for r in rr if r['pair'] not in s],[r for r in rr if r['pair'] in s]))
    else:
        cats={r['category'] for r in roster()};excluded=set(plan['category_groups'][outer]);cats=sorted(cats-excluded,key=digest);groups=[set(cats[j::3]) for j in range(3)];cat={r['id']:r['category'] for r in roster()}
        for group in groups:
            tr=[r for r in rr if cat[r['a']] not in group and cat[r['b']] not in group];val=[r for r in rr if cat[r['a']] in group or cat[r['b']] in group];validate_partition({r[k] for r in tr for k in ('a','b')},{i for i in cat if cat[i] in group});out.append((tr,val))
    assert all(a and b for a,b in out);return out

def fit_one(rep,source,kind,train,cfg,seed,validation=None,epochs=120,binary=False):
    (t,x),path=transform(rep,source,train,cfg['dim'],binary);a,b,q,k,n=arrays(train)
    if kind=='L':m=fit_linear(x,a,b,q,k,n,penalty=cfg['penalty'])
    else:m=fit_neural(x,a,b,q,k,n,width=cfg['width'],seed=seed,penalty=cfg['penalty'],validation=None if validation is None else arrays(validation),epochs=epochs)
    if not m['finite']:raise FloatingPointError('nonfinite model')
    return dict(model=m,transform=path),x

def forecast(fit,x,rr):return logits(fit['model'],x,*arrays(rr)[:3])

def run_panel(rr,test,rep,source,kind,name,mode='edge',outer=0,binary=False,reduced=False):
    cache=ROOT/'fits'/name/(rep+'_'+kind+'.json')
    if cache.exists():return read(cache)
    cv=inner(rr,mode,outer);attempt=[];grid=configs(kind,reduced);losses=[]
    for ci,cfg in enumerate(grid):
        vals=[];epochs={str(s):[] for s in (SEEDS if kind=='N' else [0])};oof=[]
        for j,(tr,va) in enumerate(cv):
            pp=[]
            for seed in (SEEDS if kind=='N' else [0]):
                p=ROOT/'TRAINING_LOGS'/name/f'{rep}_{kind}_candidate{ci}_inner{j}_seed{seed}.json'
                if p.exists():fit=read(p);(_,x),_=transform(rep,source,tr,cfg['dim'],binary)
                else:
                    fit,x=fit_one(rep,source,kind,tr,cfg,seed,va,binary=binary);freeze(p,dict(fit,config=cfg,training_pairs=sorted({r['pair'] for r in tr}),validation_pairs=sorted({r['pair'] for r in va})))
                m=fit['model'];attempt.append(dict(path=str(p),finite=m['finite'],converged=m['converged'],termination=m.get('termination',m.get('message')),parameter_count=m['parameter_count']));epochs[str(seed)].append(m.get('best_epoch',0));pp.append(expit(forecast(fit,x,va)))
            probability=np.mean(pp,axis=0);e=logit(np.clip(probability,1e-15,1-1e-15));a,b,q,k,n=arrays(va);vals.append(metrics(e,k,n,a,b)['log_loss']);oof.extend([dict(r,eta=float(v)) for r,v in zip(va,e)])
        losses.append(dict(config=cfg,mean_loss=float(np.mean(vals)),fold_losses=vals,epochs=epochs,oof=oof))
    best=min(range(len(losses)),key=lambda i:(losses[i]['mean_loss'],i));chosen=losses[best];cfg=chosen['config'];final=[];pp=[];ss=[];gammas=[]
    for seed in (SEEDS if kind=='N' else [0]):
        epochs=max(1,int(np.median(chosen['epochs'][str(seed)]))) if kind=='N' else 0
        fit,x=fit_one(rep,source,kind,rr,cfg,seed,epochs=epochs,binary=binary);final.append(fit);pp.append(expit(forecast(fit,x,test)));s,g=scores(fit['model'],x);ss.append(s.tolist());gammas.append(g)
    # Scalar temperature trained solely on selected-candidate inner out-of-fold predictions.
    oo=chosen['oof'];a,b,q,k,n=arrays(oo);e=np.array([r['eta'] for r in oo]);w=weights(a,b,n);cal=minimize_scalar(lambda z:float(w@loss(e*np.exp(z),k,n)),bounds=(-3,3),method='bounded');temp=float(np.exp(cal.x))
    p=np.mean(pp,axis=0);e=logit(np.clip(p,1e-15,1-1e-15));records=[dict(r,eta=float(v),probability=float(pv),calibrated_eta=float(v*temp),calibrated_probability=float(expit(v*temp)),seed_probabilities=[float(s[j]) for s in pp]) for j,(r,v,pv) in enumerate(zip(test,e,p))]
    result=dict(name=name,representation=rep,kind=kind,binary=binary,selected=cfg,inner_grid=[{k:v for k,v in r.items() if k!='oof'} for r in losses],attempts=attempt,final=final,source_scores=ss,source_gammas=gammas,calibration_slope=temp,predictions=records,training_pairs=sorted({r['pair'] for r in rr}),training_outcomes=sorted({r[k] for r in rr for k in ('a','b')}),selection='equal inner-fold mean loss; two seeds probability averaged; no final-test model selection')
    freeze(cache,result);print('DONE',name,rep,kind,'best',cfg,flush=True)
    return result

def baseline(test,name):
    from scipy.special import ndtr
    if name=='chance':p=np.full(len(test),.5)
    elif name=='base_rate':
        train=[r for r in original() if r['split']=='train'];k=sum(r['k'] for r in train);n=sum(r['n'] for r in train);p=np.full(len(test),(k+.5)/(n+1))
    else:
        u=read(SOURCE/'checkpoints'/(name+'_final.json'))['utilities'];p=np.array([ndtr((u[str(r['a'])]['mean']-u[str(r['b'])]['mean'])/np.sqrt(u[str(r['a'])]['variance']+u[str(r['b'])]['variance']+1e-5)) for r in test])
    # Extreme legacy probabilities retained as stable analytic log-CDF logits.
    if name in ('observed_only','source_augmented'):
        from scipy.special import log_ndtr
        h=np.array([(u[str(r['a'])]['mean']-u[str(r['b'])]['mean'])/np.sqrt(u[str(r['a'])]['variance']+u[str(r['b'])]['variance']+1e-5) for r in test]);e=log_ndtr(h)-log_ndtr(-h)
    else:e=logit(p)
    return [dict(r,eta=float(z),probability=float(v),calibrated_eta=float(z),calibrated_probability=float(v),seed_probabilities=[float(v)]) for r,z,v in zip(test,e,p)]

def run():
    offline();
    if (ROOT/'original/RUNTIME.json').exists() and (ROOT/'original/PREDICTIONS.csv').exists():return rows(ROOT/'original/PREDICTIONS.csv')
    start=time.monotonic();source=inputs();rr=original();train=[r for r in rr if r['split']=='train'];test=[r for r in rr if r['split']=='holdout'];sp=read(ROOT/'SPLIT_MANIFEST.json');allpred=[]
    for panel in ['edge']+['category'+str(j) for j in range(5)]:
        outer=0 if panel=='edge' else int(panel[-1]);mode='edge' if panel=='edge' else 'category'
        tr=train if mode=='edge' else [r for r in train if sp['outcome_category_fold'][str(r['a'])]!=outer and sp['outcome_category_fold'][str(r['b'])]!=outer]
        te=test if mode=='edge' else [r for r in test if sp['reserved_edge_owner_fold'][r['pair']]==outer]
        assert tr and te
        if mode!='edge':validate_partition({r[k] for r in tr for k in ('a','b')},[int(i) for i,f in sp['outcome_category_fold'].items() if f==outer])
        for rep in REPS:
            for kind in ['L','N']:
                result=run_panel(tr,te,rep,source[rep],kind,panel,mode,outer)
                allpred.extend([dict(r,panel=panel,model=rep+'_'+kind,both_unseen=(mode!='edge' and sp['outcome_category_fold'][str(r['a'])]==outer and sp['outcome_category_fold'][str(r['b'])]==outer)) for r in result['predictions']])
        if mode=='edge':
            for name in ['chance','base_rate','observed_only','source_augmented']:
                allpred.extend(dict(r,panel=panel,model=name,both_unseen=False) for r in baseline(te,name))
        CACHE.clear()
    # Practical binary bag-of-words sensitivity uses same primary split and nesting.
    for rep in [r for r in REPS if r.endswith('bow')]:
        for kind in ['L','N']:
            v=run_panel(train,test,rep,source[rep],kind,'binary_edge',binary=True);allpred.extend(dict(r,panel='binary_edge',model=rep+'_'+kind,both_unseen=False) for r in v['predictions'])
    csvsave('original/PREDICTIONS.csv',allpred);save('original/RUNTIME.json',dict(seconds=time.monotonic()-start));return allpred
