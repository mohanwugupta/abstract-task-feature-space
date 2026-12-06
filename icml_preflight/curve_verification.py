"""Verify negative audit curves without changing their prespecified estimator."""
from .core import *
from .readout import arrays,fit,predict
from .replay import eta_from_record,stable
from .curves import owner

def run(source,out):
    dataset=out/'model_agnostic_dataset';mapping=read(dataset/'category_folds.json')['outcome_category_fold'];source_rows=rows(dataset/'source_edges.csv');edges={r['pair_id']:dict(a=int(r['a']),b=int(r['b']),pair_id=r['pair_id'],slots=[[None]*10,[None]*10]) for r in source_rows if r['split']=='train'}
    for r in rows(dataset/'luna_raw_source_slots.csv'):
        if r['split']=='train':edges[r['pair_id']]['slots'][0 if int(r['q'])==1 else 1][int(r['slot'])]=None if r['canonical_i']=='' else int(r['canonical_i'])
    val=sorted(edges.values(),key=lambda e:e['pair_id']);a,b,q,k,n=arrays(val);reports=[]
    for rep in ['R0','R1','R2']:
        X=np.load(dataset/f'{rep}_frozen_embeddings.npy');eta=np.zeros(len(a));selected=[]
        for fold in range(5):
            file=Path(f'artifacts/utility_nonlinear_choice_v1/fits/category{fold}/{rep}_dense_L.json');members,_=eta_from_record(source,file,X);meta=read(source/file);penalty=meta['selected']['penalty'];selected.append(penalty);ix=np.flatnonzero(np.repeat([owner(e,mapping)==fold for e in val],2));eta[ix]=stable(members,a[ix],b[ix],q[ix])[0]
            if rep=='R0' and fold==0:
                train=[e for e in val if mapping[str(e['a'])]!=fold and mapping[str(e['b'])]!=fold];m=fit(X,*arrays(train),penalty=penalty);pred=predict(m,X,a[ix],b[ix],q[ix]);error=float(np.max(abs(pred-eta[ix])))
                if error>1e-4:raise ValueError('Independent optimizer does not match frozen reference configuration')
                verification=dict(representation=rep,fold=fold,penalty=penalty,max_abs_logit_difference=error,status='PASS',purpose='implementation check at already selected historical parameter, NOT a new curve configuration or selected repair')
        reports.append(dict(representation=rep,historical_frozen_selected_penalties=selected,source_training_graph_OOF_metrics=metrics(eta,k,n,a,b),scope='OOF on historical training edges, not reserved/factorial and not used to alter frozen curve plan'))
    write(out/'CURVE_NEGATIVE_RESULT_VERIFICATION.json',dict(status='PASS',independent_optimizer_check=verification,historical_frozen_fits_descriptive_replay=reports,conclusion='Primary fixed.01 negative results are preserved. Low repetition sensitivity is not adequate absolute prediction. Historical adaptive graph and fixed regularization differ from original reserved evaluation; causal attribution unresolved.'))
    return reports
