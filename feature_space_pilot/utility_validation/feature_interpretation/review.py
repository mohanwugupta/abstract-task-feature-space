"""Limited consistency audit of already-collected independent AI judgments."""
from collections import Counter
from pathlib import Path
import numpy as np

from ..storage import freeze
from .audit import read,table
from .annotation import verify_seal
from .numeric import cosine
from . import sources


def run(config):
    verify_seal(config);out=Path(config['output_root']);root=Path(config['source_root']);ids={r['feature_id'] for r in read(out/'semantic/feature_classes.json')};rows=[]
    recovery=read(root/'semantic_review/validation_review_recovery.json')['replacements']
    for scope in ('screen','development','validation'):
        first={r['outcome_id']:r for r in read(root/'semantic_review'/f'{scope}_jobs.json')}
        second=read(root/'semantic_review'/f'{scope}_second_jobs.json')
        for j in second:
            a=first[j['outcome_id']];jid=recovery.get(j['job_id'],j['job_id'])
            ra=read(root/'elicitation/receipts'/a['job_id']/'result.json')['value']['ratings'];rb=read(root/'elicitation/receipts'/jid/'result.json')['value']['ratings']
            aa={a['crosswalk'][r['id']]:r for r in ra};bb={j['crosswalk'][r['id']]:r for r in rb}
            for fid in sorted(set(aa)&set(bb)&ids):
                x=aa[fid];y=bb[fid]
                rows.append(dict(scope=scope,outcome_id=j['outcome_id'],feature_id=fid,first_support=x['support'],second_support=y['support'],support_agrees=x['support']==y['support'],first_kind=x['kind'],second_kind=y['kind'],kind_agrees=x['kind']==y['kind'],literal_signature_agrees=x['signature']==y['signature'],first_response_job=a['job_id'],second_response_job=jid))
    table(out/'semantic/existing_independent_judgment_audit.csv',rows)
    observed=float(np.mean([r['support_agrees'] for r in rows]));a=Counter(r['first_support'] for r in rows);b=Counter(r['second_support'] for r in rows);expected=sum(a[k]*b[k] for k in set(a)|set(b))/len(rows)**2
    summary=dict(n_feature_ratings=len(rows),n_outcomes=len({r['outcome_id'] for r in rows}),support_agreement=observed,support_kappa=(observed-expected)/(1-expected),kind_agreement=float(np.mean([r['kind_agrees'] for r in rows])),literal_signature_agreement=float(np.mean([r['literal_signature_agrees'] for r in rows])),human_raters=0,new_theme_labels_independently_validated=False,scope='Existing Sol/Luna support/type ratings, not independent validation of the new lexical taxonomy. Free-form signature disagreement can reflect paraphrase, not true role disagreement. No independent-sentence inference.')
    freeze(out/'semantic/annotation_audit.json',summary)
    data=sources.load(config);models=data['final'];from .numeric import recover
    r=data['e'][data['owners']<60].mean(0);p,_=recover(models['B0'],r);m,_=recover(models['baseline_mean'],r);v=np.asarray(models['B0']['pca']['axes'])[:models['B0']['k']];parallel=v.T@(v@m);orth=m-parallel;sent=data['e'][data['owners']<60]-r
    geometry=dict(projected_mean_vs_pca_direction_cosine=cosine(parallel,p),training_mean_score_variance=float(np.var(sent@m)),training_parallel_score_variance=float(np.var(sent@parallel)),training_orthogonal_score_variance=float(np.var(sent@orth)),orthogonal_fraction_of_training_score_variance=float(np.var(sent@orth)/np.var(sent@m)),training_parallel_orthogonal_covariance=float(np.cov(sent@parallel,sent@orth,ddof=0)[0,1]),status='Post hoc algebraic scaling/subspace diagnostic, no coordinate removed, no model retrained or selected')
    freeze(out/'classes/score_geometry_diagnostic.json',geometry)
    return summary
