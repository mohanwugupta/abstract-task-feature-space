"""Raw original-source adapter; stable probability ensembles, no new-choice access."""
import joblib
import numpy as np
from scipy.special import log_expit,logsumexp
from utility_nonlinear_choice.engine import scores
from .core import *
from .plan import bank

def stable_forecast(differences,gammas,q):
    d=np.asarray(differences,float);g=np.asarray(gammas,float)
    if d.shape!=g.shape or not np.isfinite(d).all() or not np.isfinite(g).all():raise ValueError('Nonfinite/mismatched scores')
    if q==0:z=np.concatenate([d+g,d-g])
    elif q in (-1,1):z=d+g*q
    else:raise ValueError('Order sign')
    lp=float(logsumexp(log_expit(z))-np.log(len(z)));ln=float(logsumexp(log_expit(-z))-np.log(len(z)))
    if not np.isfinite([lp,ln]).all() or not np.isclose(np.logaddexp(lp,ln),0,atol=1e-12):raise ValueError('Invalid stable probabilities')
    return dict(p=float(np.exp(lp)),log_p=lp,log_1mp=ln)

def run(root=ROOT):
    verify_seal(root/'representations/REPRESENTATION_SEAL.json');manifest=read(root/'models/MODEL_MANIFEST.json');docs=read(root/'representations/docs.json');oo,pp,_=bank();index={r['outcome_id']:i for i,r in enumerate(oo)}
    oriented=[];marginal=[];seeds=[];lex=[]
    for row in manifest:
        name=row['model'];p=Path(row['checkpoint'])
        if sha(p)!=row['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        fit=read(p);rep=name[:2];source=np.load(root/f'representations/E0_{rep}.npy') if '_dense_' in name else docs[rep]
        ss=[];gg=[]
        for f in fit['final']:
            if sha(f['transform'])!=row['transforms'][f['transform']]:raise ValueError('Transform changed')
            t=joblib.load(f['transform']);x=t.apply(source);s,g=scores(f['model'],x);ss.append(s);gg.append(g)
            if name.startswith('R0_bow_num'):
                numbers=sorted({n for text in source for n in __import__('re').findall(r'\b\d+\b',text)});v=t.vectorizer.vocabulary_
                identical=[]
                for pair in pp:
                    if pair['pair_class']=='tradeoff':
                        diff=x[index[pair['outcome_i_id']]]-x[index[pair['outcome_j_id']]]
                        if not np.any(diff.data if hasattr(diff,'nnz') else diff):identical.append(pair['pair_id'])
                lex.append(dict(model=name,seed=f['model'].get('seed',0),out_of_vocabulary_numbers=[n for n in numbers if n not in v],identical_tradeoff_inputs=identical))
        for pair in pp:
            a,b=index[pair['outcome_i_id']],index[pair['outcome_j_id']];d=np.asarray(ss)[:,a]-np.asarray(ss)[:,b];g=np.asarray(gg)
            base=dict(experiment_id=EXPERIMENT,stimulus_release=RELEASE,model=name,pair_id=pair['pair_id'],family_id=pair['family_id'],construction=pair['construction'],pair_class=pair['pair_class'],outcome_i_id=pair['outcome_i_id'],outcome_j_id=pair['outcome_j_id'],checkpoint_sha256=row['checkpoint_sha256'])
            marginal.append(dict(base,**stable_forecast(d,g,0)))
            for q,order in [(1,'i_first'),(-1,'j_first')]:
                v=stable_forecast(d,g,q);reverse=stable_forecast(-d,g,-q)
                if not np.isclose(v['log_p'],reverse['log_1mp'],atol=1e-10):raise ValueError('Canonical reversal failure')
                oriented.append(dict(base,display_order=order,**v))
                for k in range(len(d)):seeds.append(dict(base,display_order=order,seed=fit['final'][k]['model'].get('seed',0),**stable_forecast(d[k:k+1],g[k:k+1],q)))
    if len(marginal)!=8400 or len(oriented)!=16800:raise ValueError('Mandatory panel incomplete')
    table(root/'predictions/MARGINAL.csv',marginal);table(root/'predictions/ORIENTED.csv',oriented);table(root/'predictions/PER_SEED.csv',seeds)
    table(root/'predictions/CHANCE.csv',[dict(model='chance',pair_id=p['pair_id'],p=.5,log_p=-np.log(2),log_1mp=-np.log(2)) for p in pp]);freeze(root/'predictions/LEXICAL_DIAGNOSTICS.json',lex)
    freeze(root/'predictions/NUMERICAL_CHECKS.json',dict(marginal_rows=8400,oriented_rows=16800,finite=True,rounded_zero_or_one=sum(r['p'] in (0.,1.) for r in marginal),stable_unclipped=True,ensemble='mean probabilities across seeds, then equally across two display orders'))
    return marginal

def prospective_seal(root=ROOT):
    if (root/'PREDICTION_SEAL.json').exists():verify_seal(root/'PREDICTION_SEAL.json');return
    required=[root/'predictions/MARGINAL.csv',root/'predictions/ORIENTED.csv',root/'models/MODEL_MANIFEST.json',root/'representations/REPRESENTATION_SEAL.json']
    for p in required:
        if not p.exists():raise ValueError('Missing prospective dependency: '+str(p))
    from .plan import preference_jobs
    if any((root/'collection/receipts'/digest(j['job_id'])).exists() for j in preference_jobs()):raise ValueError('Cannot establish prospective predictions after preference dispatch')
    audit=read(root/'INPUT_AUDIT.json');paths=[Path(p) for p in audit['files']]
    for d in ('models','representations','predictions','plan','preflight'):paths.extend(p for p in (root/d).rglob('*') if p.is_file())
    paths.extend([root/'INPUT_AUDIT.json',root/'RUN_CONFIG.json',root/'AUTHORIZATION.json',root/'GENERATION_EXECUTION_SEAL.json',root/'PARSER_DEPENDENCIES.json',root/'PRELAUNCH_VERIFICATION.json'])
    paths.extend([root/'CODE_REVISION.json',root/'TDD_RED.json',root/'FINAL_OFFLINE_CHECKS.json'])
    paths.extend(Path(p) for p in read(root/'PARSER_DEPENDENCIES.json')['files'])
    paths.extend([REP/'model_seals/E0.json',root/'TEST_GREEN_final_v3.txt'])
    paths.extend(Path(p) for p in read(REP/'model_seals/E0.json')['files'])
    # Known generation identities only: no new preference store is read by this stage.
    from .plan import generation_jobs
    for j in generation_jobs():paths.extend((root/'collection/receipts'/digest(j['job_id'])).rglob('*.json'))
    paths.extend(Path('utility_factorial_ood').glob('*.py'));paths.extend(Path('tests/utility_validation/factorial_ood').glob('*.py'))
    seal(root/'PREDICTION_SEAL.json',paths,created_at=now(),experiment_id=EXPERIMENT,environment=environment(),primary='R1_dense_L: family-balanced tradeoff log loss minus log(2)',new_preference_responses_read=0)
