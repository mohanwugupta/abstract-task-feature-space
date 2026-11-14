"""Spherical k-means: weighted cosine assignment and normalized sum updates."""
from collections import Counter
import numpy as np
from scipy.optimize import linear_sum_assignment


def unit(x):
    x=np.asarray(x,float);norm=np.linalg.norm(x,axis=-1,keepdims=True)
    if np.any(norm<1e-14) or not np.isfinite(x).all():raise ValueError('Nonfinite/zero vector has no spherical direction')
    return x/norm


def assign(x,centers):
    scores=np.asarray(x)@np.asarray(centers).T
    labels=np.argmax(scores,axis=1)  # NumPy chooses the smallest index on exact ties.
    sorted_scores=np.sort(scores,axis=1)
    return labels,scores[np.arange(len(scores)),labels],sorted_scores[:,-1]-sorted_scores[:,-2] if len(centers)>1 else np.full(len(x),np.nan)


def initialize(x,k,rng,weights):
    chosen=[int(rng.choice(len(x),p=weights/weights.sum()))]
    while len(chosen)<k:
        similarity=np.max(x@x[chosen].T,axis=1)
        p=weights*np.maximum(0,1-similarity);p[chosen]=0
        index=int(rng.choice(len(x),p=p/p.sum())) if p.sum()>1e-14 else next(i for i in range(len(x)) if i not in chosen)
        chosen.append(index)
    return x[chosen].copy(),chosen


def fit(x,k,*,seed,weights=None,max_iter=300,tolerance=1e-10,initial=None):
    x=np.asarray(x,float)
    if x.ndim!=2 or not np.allclose(np.linalg.norm(x,axis=1),1,atol=1e-6,rtol=0):raise ValueError('Spherical inputs must be unit length')
    if not 1<=k<=len(x):raise ValueError('K exceeds represented observations')
    x=unit(x);weights=np.ones(len(x)) if weights is None else np.asarray(weights,float)
    if weights.shape!=(len(x),) or np.any(weights<=0):raise ValueError('Positive clustering weights required')
    rng=np.random.default_rng(seed)
    centers,chosen=initialize(x,k,rng,weights) if initial is None else (unit(initial),[])
    history=[];reseeds=[];previous_labels=None;previous_objective=None;converged=False
    for iteration in range(max_iter):
        labels,best,_=assign(x,centers);new=np.empty_like(centers);empty=[]
        for j in range(k):
            summed=(x[labels==j]*weights[labels==j,None]).sum(0)
            if np.linalg.norm(summed)<1e-14:empty.append(j)
            else:new[j]=unit(summed[None])[0]
        # Deterministic farthest current point, with distinct reseed points.
        order=np.lexsort((np.arange(len(x)),best));used=set()
        for j in empty:
            i=next(int(v) for v in order if int(v) not in used);used.add(i);new[j]=x[i]
            reseeds.append(dict(iteration=iteration,cluster=j,input_index=i,reason='empty_or_zero_sum'))
        centers=new;new_labels,new_best,_=assign(x,centers);objective=float(weights@new_best)
        if previous_objective is not None and not empty and objective<previous_objective-1e-8:
            raise ValueError('Spherical cosine objective decreased without a reseed')
        history.append(dict(iteration=iteration,objective=objective,reseeded_clusters=empty))
        stable=previous_labels is not None and np.array_equal(new_labels,previous_labels)
        close=previous_objective is not None and abs(objective-previous_objective)<=tolerance*max(1,abs(previous_objective))
        previous_labels=new_labels.copy();previous_objective=objective
        if not empty and (stable or close):converged=True;break
    labels,best,margin=assign(x,centers)
    return dict(centers=centers,labels=labels,objective=float(weights@best),seed=int(seed),
                iterations=len(history),history=history,reseeds=reseeds,converged=converged,
                initial_input_indices=chosen,sizes=np.bincount(labels,minlength=k).tolist())


def multistart(x,k,seeds,*,weights=None,max_iter=300,tolerance=1e-10):
    runs=[fit(x,k,seed=s,weights=weights,max_iter=max_iter,tolerance=tolerance) for s in seeds]
    index=max(range(len(runs)),key=lambda i:(runs[i]['objective'],-i))
    return runs[index],runs


def align(reference,other):
    i,j=linear_sum_assignment(-(np.asarray(reference)@np.asarray(other).T))
    mapping=np.empty(len(other),int);mapping[j]=i;return mapping


def group_vectors(x,group_index,*,occurrence_weights=None):
    x=np.asarray(x,float);g=np.asarray(group_index);weights=np.ones(len(x)) if occurrence_weights is None else np.asarray(occurrence_weights,float)
    ids=sorted(set(g));vectors=unit(np.asarray([(x[g==i]*weights[g==i,None]).sum(0) for i in ids]))
    return vectors,np.ones(len(ids))


def outcome_resample(owners,*,seed):
    owners=np.asarray(owners);rng=np.random.default_rng(seed);unique=sorted(set(owners))
    draws=rng.choice(unique,len(unique),replace=True);counts=Counter(draws.tolist())
    indices=np.concatenate([np.flatnonzero(owners==i) for i in draws])
    return indices,dict(counts)
