"""Exact frozen-model algebra and outcome/category-level summaries. No fitting."""
from collections import defaultdict
import numpy as np


def recover(model,reference):
    ridge=model.get('ridge',model.get('model'));r=np.asarray(reference,float)
    beta=np.asarray(ridge['weights'],float);scale=np.asarray(ridge['scale'],float);center=np.asarray(ridge['mean'],float)
    if beta.shape!=scale.shape or beta.shape!=center.shape or np.any(scale<=0):raise ValueError('Invalid fitted scale/coefficients')
    gamma=beta/scale
    if model.get('mode','pca' if 'pca' in model else 'mean')=='pca':
        p=model['pca'];k=int(model['k']);axes=np.asarray(p['axes'],float)[:k];mu=np.asarray(p['mean'],float)
        if len(gamma)!=k:raise ValueError('PCA fitted K/weight mismatch')
        w=axes.T@gamma;offset=float(ridge['intercept']-center@gamma+(r-mu)@w)
    else:
        w=gamma;offset=float(ridge['intercept']+(r-center)@w)
    if w.shape!=r.shape or not np.isfinite(w).all():raise ValueError('Original embedding dimension mismatch')
    return w,offset


def decompose(embeddings,weights,direction,reference,offset):
    e=np.asarray(embeddings,float);weights=np.asarray(weights,float);w=np.asarray(direction,float);r=np.asarray(reference,float)
    if e.ndim!=2 or len(weights)!=len(e) or np.any(weights<0) or not np.isclose(weights.sum(),1):raise ValueError('Original outcome pooling weights must sum to one')
    scores=(e-r)@w;contributions=weights*scores
    return dict(direction_scores=scores,contributions=contributions,prediction=float(offset+contributions.sum()),reference_intercept=float(offset))


def allocate(contributions,labels):
    result=defaultdict(float)
    for value,classes in zip(contributions,labels):
        classes=sorted(set(classes)) or ['uncodable']
        for label in classes:result[label]+=float(value)/len(classes)
    return dict(result)


def neutralize(prediction,contributions,labels,target):
    return float(prediction-sum(float(c) for c,classes in zip(contributions,labels) if target in (classes or ['uncodable'])))


def block_interval(values,groups, *,seed=1,repetitions=1999,minimum_groups=3,statistic='mean'):
    v=np.asarray(values,float);g=np.asarray(groups);unique=sorted(set(g));fn=np.mean if statistic=='mean' else np.median
    estimate=float(fn(v)) if len(v) else None
    if len(unique)<minimum_groups:return dict(estimate=estimate,low=None,high=None,n_groups=len(unique),status='unresolved: fewer than three source-category blocks')
    rng=np.random.default_rng(seed);values=[]
    # Resample full outcome bundles, retaining every proposition within a bundle.
    for _ in range(repetitions):
        ix=np.concatenate([np.flatnonzero(g==x) for x in rng.choice(unique,len(unique),replace=True)])
        values.append(float(fn(v[ix])))
    return dict(estimate=estimate,low=float(np.quantile(values,.025)),high=float(np.quantile(values,.975)),n_groups=len(unique),status='descriptive category-block interval')


def association(x,y):
    from scipy.stats import spearmanr
    x=np.asarray(x,float);y=np.asarray(y,float)
    if len(x)<3 or np.ptp(x)<1e-12 or np.ptp(y)<1e-12:return dict(pearson=None,spearman=None,n=len(x))
    return dict(pearson=float(np.corrcoef(x,y)[0,1]),spearman=float(spearmanr(x,y).statistic),n=len(x))


def demean(x,groups):
    x=np.asarray(x,float);g=np.asarray(groups);out=x.copy()
    for group in set(groups):out[g==group]-=x[g==group].mean()
    return out


def cosine(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float);den=np.linalg.norm(a)*np.linalg.norm(b)
    return float(a@b/den) if den else None
