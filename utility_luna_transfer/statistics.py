"""Observed-response orientation and conditional category-block uncertainty."""
import warnings
import numpy as np
from scipy.stats import spearmanr,kendalltau


def rank_scores(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float)
    if len(y)!=len(p) or len(y)<2 or not np.isfinite(y).all() or not np.isfinite(p).all():raise ValueError('Invalid aligned scores')
    if np.ptp(y)==0 or np.ptp(p)==0:return dict(spearman=None,kendall=None)
    return dict(spearman=float(spearmanr(y,p).statistic),kendall=float(kendalltau(y,p,variant='b').statistic))


def scores(y,p):
    y=np.asarray(y,float);p=np.asarray(p,float);ss=float(((y-y.mean())**2).sum())
    return dict(mae=float(np.mean(np.abs(y-p))),r2=1-float(((y-p)**2).sum())/ss if ss else None,**rank_scores(y,p))


def positive_affine(x,y):
    x=np.asarray(x,float);y=np.asarray(y,float)
    if np.ptp(x)==0:raise ValueError('No positive slope can be estimated')
    b=float(((x-x.mean())@(y-y.mean()))/((x-x.mean())@(x-x.mean())))
    if b<=0:raise ValueError('Alignment requires a positive slope')
    return float(y.mean()-b*x.mean()),b


def blocks(groups,repetitions=1999,seed=20261113):
    groups=np.asarray(groups);unique=sorted(set(groups));rng=np.random.default_rng(seed)
    indices=[np.flatnonzero(groups==g) for g in unique]
    return [np.concatenate([indices[i] for i in rng.integers(len(unique),size=len(unique))]) for _ in range(repetitions)]


def interval(values):
    values=[x for x in values if x is not None and np.isfinite(x)]
    return dict(low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)),n_estimable=len(values)) if values else dict(low=None,high=None,n_estimable=0)


def uncertainty(y,p,groups,*,rank_only=False,repetitions=1999):
    fn=rank_scores if rank_only else scores
    point=fn(y,p);samples={k:[] for k in point};y=np.asarray(y);p=np.asarray(p)
    for ix in blocks(groups,repetitions):
        for k,v in fn(y[ix],p[ix]).items():samples[k].append(v)
    return dict(point=point,ci95={k:interval(v) for k,v in samples.items()},resampling='whole source categories with replacement; outcome-weighted statistics; conditional on shared fitted utility graph',n_categories=len(set(groups)))


def paired_errors(y,a,b,groups):
    delta=np.abs(np.asarray(y)-a)-np.abs(np.asarray(y)-b)
    return dict(mae_difference=float(delta.mean()),ci95=interval([float(delta[i].mean()) for i in blocks(groups)])),delta


def rank_overlap(y,p):
    n=len(y);k=max(1,int(np.ceil(n*.1)))
    # Exact deterministic top/bottom deciles; stable ID order breaks boundary ties.
    a=np.argsort(y,kind='stable');b=np.argsort(p,kind='stable')
    return dict(k=k,top_overlap=len(set(a[-k:])&set(b[-k:])),bottom_overlap=len(set(a[:k])&set(b[:k])),tie_rule='stable canonical cohort order at decile boundary',descriptive=True)


def _bool(x):return x is True or str(x).lower()=='true'


def pairs(edges,predictions):
    rows=[];n_invalid=0;n_valid=0;original=0;flipped=0
    for e in edges:
        if _bool(e.get('is_pseudolabel',False)):continue
        a=int(e['a']);b=int(e['b'])
        if a not in predictions or b not in predictions:continue
        ca=int(e['count_A']);cb=int(e['count_B']);nv=int(e['n_valid']);ni=int(e['n_invalid'])
        if ca+cb!=nv:raise ValueError('Observed valid counts do not add up')
        n_invalid+=ni;n_valid+=nv;original+=int(e['n_original']);flipped+=int(e['n_flipped'])
        difference=float(predictions[a]-predictions[b]);direction=int(np.sign(difference));observed=int(np.sign(ca-cb))
        rows.append(dict(a=a,b=b,score_a=float(predictions[a]),score_b=float(predictions[b]),difference=difference,predicted_direction=direction,observed_direction=observed,count_A=ca,count_B=cb,n_valid=nv,n_invalid=ni,n_original=int(e['n_original']),n_flipped=int(e['n_flipped']),observed_tie=observed==0,predicted_tie=direction==0,correct=bool(direction==observed) if observed else None))
    resolved=[r for r in rows if not r['observed_tie']];correct=sum(r['correct'] for r in resolved)
    return rows,dict(sampled_edges=len(edges),covered_edges=len(rows),resolved_edges=len(resolved),observed_ties=len(rows)-len(resolved),predicted_ties=sum(r['predicted_tie'] for r in rows),correct=correct,accuracy_resolved=correct/len(resolved) if resolved else None,n_valid=n_valid,n_invalid=n_invalid,n_original=original,n_flipped=flipped,probability_losses='unestimable: no independent training calibration; directions only',tie_rule='strict sign of valid A minus B; predicted ties count incorrect for resolved observations')
