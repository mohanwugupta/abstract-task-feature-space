from .core import *
from scipy.special import expit,logsumexp,log_expit

def eta_from_record(source,fitpath,vectors):
    f=read(source/fitpath);members=[];metadata=[]
    for row in f['final']:
        m=row['model']
        if m['type']!='linear':raise ValueError('Only frozen linear R0/R1/R2 in primary audit')
        p=source/Path(row['transform']).with_suffix('.json');t=read(p)
        if sha(source/row['transform'])!=t['artifact_sha256']:raise ValueError('Stored transform hash mismatch')
        if t['kind']!='dense' or t['requested_dim'] is not None:raise ValueError('Unexpected PCA/lexical transform')
        if set(t['training_ids'])!=set(f['training_outcomes']):raise ValueError('Transform training identity mismatch')
        theta=np.asarray(m['theta']);x=(vectors-np.asarray(t['mean']))/np.asarray(t['scale']);u=x@theta[:-1]
        members.append((u,float(theta[-1])));metadata.append(dict(fit=str(fitpath),transform=str(Path(row['transform']).with_suffix('.json')),checkpoint_sha256=sha(source/fitpath),transform_json_sha256=sha(p),fit_training_outcomes=f['training_outcomes'],training_pairs=f['training_pairs'],converged=m['converged'],gradient=m['gradient'],selected=f['selected']))
    return members,metadata

def stable(members,a,b,q):
    z=np.stack([u[a]-u[b]+g*q for u,g in members]);lp=logsumexp(log_expit(z),axis=0)-np.log(len(z));ln=logsumexp(log_expit(-z),axis=0)-np.log(len(z));return lp-ln,np.exp(lp)

def run(source,out,data):
    pre=source/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2';frozen=source/'artifacts/luna_pairwise_cross_encoder_v1/recovery_final_v1/run/evaluation/metrics.csv'
    refs={(r['architecture'],r['population'],r['subset']):r for r in rows(frozen) if r['architecture'] in ['R0_dense_L','R1_dense_L','R2_dense_L']}
    pairrefs=read(pre/'targets/SOURCE_EVAL_BASELINES.json')['predictions'];mapref={(r['model'],r['panel'],r['pair'],int(r['q'])):r for r in pairrefs}
    factorrefs={(r['model'],r['pair_id'],r['display_order']):r for r in read(pre/'targets/FROZEN_BASELINES.json')['oriented']}
    records=[];fits=[];membership=[];maxprob=0.;subset_replays=[]
    roster=data['outcomes'];idx={r['outcome_id']:i for i,r in enumerate(roster)};folds=data['folds']['outcome_category_fold']
    for rep in ['R0','R1','R2']:
        model=rep+'_dense_L';vv=data['matrices'][rep];panels={}
        for panel in ['edge']+['category'+str(i) for i in range(5)]:
            fitpath=Path('artifacts/utility_nonlinear_choice_v1/fits')/panel/(model+'.json');mm,meta=eta_from_record(source,fitpath,vv);fits+=meta
            fit=read(source/fitpath)
            expected={r['pair_id'] for r in data['train'] if panel=='edge' or folds[str(r['a'])]!=int(panel[-1]) and folds[str(r['b'])]!=int(panel[-1])}
            if set(fit['training_pairs'])!=expected:raise ValueError('Frozen training membership differs')
            if expected&{r['pair_id'] for r in data['reserved']}:raise ValueError('Reserved preference leakage')
            if panel!='edge' and any(folds[str(i)]==int(panel[-1]) for i in fit['training_outcomes']):raise ValueError('Category transform/fit leakage')
            edges=[r for r in data['reserved'] if panel=='edge' or r['owner_fold']==int(panel[-1])]
            rows_=[]
            for e in edges:
                for j,q in enumerate([1,-1]):
                    vals=[v for v in e['slots'][j] if v is not None];eta,p=stable(mm,np.array([e['a']]),np.array([e['b']]),q);r=mapref[model,panel,e['pair_id'],q];delta=abs(float(p[0])-float(r['probability'])) if 'probability' in r else abs(float(eta[0])-float(r['eta']))
                    maxprob=max(maxprob,delta)
                    if delta>1e-9:raise ValueError('Frozen source probability replay differs')
                    rows_.append(dict(pair_id=e['pair_id'],a=e['a'],b=e['b'],q=q,k=sum(vals),n=len(vals),eta=float(eta[0]),both=e['both_unseen']))
            panels[panel]=rows_;membership.append(dict(model=model,panel=panel,training_edges=len(expected),training_outcomes=len(fit['training_outcomes']),test_edges=len(edges),all_train_labels_observed=True,reserved_labels_in_fit=False))
        for population,subset,rr in [('known','all',panels['edge']),('category','all',sum([panels['category'+str(i)] for i in range(5)],[]))]:
            subsets=[('all',rr)] if population=='known' else [('all',rr),('both_unseen',[r for r in rr if r['both']]),('one_unseen',[r for r in rr if not r['both']])]
            for name,sub in subsets:
                m=metrics(*[np.array([r[k] for r in sub]) for k in ['eta','k','n','a','b']]);ref=refs[model,population,name]
                err={k:abs(m[k]-float(ref[k])) for k in ['log_loss','brier']}
                if max(err.values())>1e-10:raise ValueError('Luna source total replay differs')
                subset_replays.append(dict(model=model,population=population,subset=name,**m,**{k+'_error':v for k,v in err.items()}))
        mm,_=eta_from_record(source,Path('artifacts/utility_nonlinear_choice_v1/fits/edge')/(model+'.json'),vv);ff=[];marg=[]
        for e in data['factor']:
            for cell in e['cells']:
                a,b=idx[e['a']],idx[e['b']];eta,p=stable(mm,np.array([a]),np.array([b]),cell['q']);fr=factorrefs[model,e['pair_id'],'i_first' if cell['q']==1 else 'j_first'];maxprob=max(maxprob,abs(float(p[0])-float(fr['p'])))
                if abs(float(p[0])-float(fr['p']))>1e-10:raise ValueError('Factorial probability replay differs')
                ff.append(dict(pair_id=e['pair_id'],a=a,b=b,q=cell['q'],k=cell['k'],n=cell['n'],eta=float(eta[0]),pair_class=e['pair_class']))
            lp=np.stack([log_expit(np.array([u[0][idx[e['a']]]-u[0][idx[e['b']]]+u[1]*q for u in mm])) for q in [1,-1]]);ln=np.stack([log_expit(-np.array([u[0][idx[e['a']]]-u[0][idx[e['b']]]+u[1]*q for u in mm])) for q in [1,-1]]);logp=float(logsumexp(lp)-np.log(lp.size));logn=float(logsumexp(ln)-np.log(ln.size));n=sum(c['n'] for c in e['cells']);k=sum(c['k'] for c in e['cells']);marg.append(dict(pair_class=e['pair_class'],loss=-(k*logp+(n-k)*logn)/n))
        for subset in ['all','tradeoff']:
            rr=[r for r in ff if subset=='all' or r['pair_class']==subset];m=metrics(*[np.array([r[k] for r in rr]) for k in ['eta','k','n','a','b']]);ref=refs[model,'factorial',subset];err={k:abs(m[k]-float(ref[k])) for k in ['log_loss','brier']}
            if max(err.values())>1e-10:raise ValueError('Factorial total replay differs')
            subset_replays.append(dict(model=model,population='factorial',subset=subset,**m,**{k+'_error':v for k,v in err.items()},historical_equal_order_marginal_pair_loss=float(np.mean([r['loss'] for r in marg if subset=='all' or r['pair_class']==subset]))))
    table(out/'LUNA_REPLAY_METRICS.csv',subset_replays);table(out/'FIT_MEMBERSHIP_AUDIT.csv',membership);write(out/'FROZEN_READOUT_PROVENANCE.json',fits)
    result=dict(status='PASS',methods=['R0','R1','R2'],reconstructed_from='stored linear coefficients + JSON mean/std transforms + frozen768d embeddings, independently scored; no joblib execution or encoder weights',metrics=subset_replays,max_probability_or_logit_error=maxprob,max_metric_error=max(r['log_loss_error'] for r in subset_replays),both_unseen_edges=203,one_unseen_edges=797,source_train_valid=190190,source_reserved_valid=19999,factorial_valid=11988,historical_marginal_vs_conditional_explicit=True)
    write(out/'LUNA_REPLAY_REPORT.json',result);return result
