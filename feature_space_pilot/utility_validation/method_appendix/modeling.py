"""Feature-row PCA with intrinsic pooling and D60-only model selection."""
from collections import defaultdict
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits

from ...io import digest
from ..analysis import fit_ridge, predict_ridge, grouped_folds
from ..embedding_pca.numeric import fit_pca
from ..embedding_pca.prediction import RepresentationCache
from ..embedding_pca.semantic import jsonable


class Cache(RepresentationCache):
    basis_bank={}

    def __init__(self,features,owner,outcome_text,groups, *, sentence_weights=None,balanced=False,max_k=20,lengths=None):
        super().__init__(features,owner,outcome_text,groups,max_k=max_k)
        self.balanced=balanced
        if sentence_weights is not None:
            w=np.asarray(sentence_weights,float)
            if len(w)!=len(self.e) or not np.isfinite(w).all() or np.any(w<0):
                raise ValueError('Invalid target-free sentence weights')
            self.mean=np.zeros_like(self.text)
            for i in range(self.n):
                ix=self.owner==i
                if not ix.any() or w[ix].sum()<=0:
                    raise ValueError('Missing feature vectors require explicit text fallback before fitting')
                self.mean[i]=w[ix]@self.e[ix]/w[ix].sum()
        if lengths is not None:
            self.quantity=np.column_stack([self.quantity,np.asarray(lengths,float)])
        self.identity=digest([self.identity,self.mean.tolist(),balanced,self.quantity.tolist()])

    def fitting_weights(self,train):
        own=self.owner[np.isin(self.owner,train)]
        return 1/np.bincount(own,minlength=self.n)[own] if self.balanced else np.ones(len(own))

    def pca(self,train):
        train=tuple(sorted(map(int,train)))
        if train not in self.pcas:
            ix=np.flatnonzero(np.isin(self.owner,train)); e=self.e[ix]
            w=self.fitting_weights(train) if self.balanced else None
            key=digest([hashlib.sha256(e.tobytes()).hexdigest(),w.tolist() if w is not None else None,min(self.max_k,len(train)-1)])
            if key not in self.basis_bank:
                with threadpool_limits(limits=1):
                    self.basis_bank[key]=fit_pca(e,k=min(self.max_k,len(train)-1),weights=w)
            p=dict(self.basis_bank[key],training_outcomes=list(train),training_feature_indices=ix.tolist(),cache_identity=self.identity,fitting_weights=self.fitting_weights(train).tolist())
            self.pcas[train]=p
        return self.pcas[train]


def select_candidate(errors,groups,simplicity):
    means={name:float(np.mean(e)) for name,e in errors.items()}
    best=min(means,key=lambda k:(means[k],simplicity.index(k)))
    ge=[float(np.mean(np.asarray(errors[best])[np.asarray(groups)==g])) for g in sorted(set(groups))]
    se=float(np.std(ge,ddof=1)/np.sqrt(len(ge))) if len(ge)>1 else 0.
    eligible=[n for n in simplicity if n in means and means[n]<=means[best]+se+1e-12]
    return dict(selected=eligible[0],best_mae=means[best],one_category_standard_error=se,mae=means,eligible=eligible,scope='D60 exploratory development reuse; not an independent confirmation')


def final_predict(cache,y,train,test,config, *, mode='pca'):
    """Targets contain training rows only; no argument can carry V120 labels."""
    y=np.asarray(y,float); train=list(map(int,train)); test=list(map(int,test))
    if len(y)!=len(train) or set(train)&set(test) or not np.isfinite(y).all():
        raise ValueError('Only aligned D60 targets accepted')
    if mode=='training_mean':
        model=dict(mode=mode,training_indices=train,k=None,alpha=None,intercept=float(y.mean()),tuning=[],test_indices=test)
        return np.repeat(y.mean(),len(test)),model
    relative=grouped_folds([cache.groups[i] for i in train],n_splits=min(config['inner_folds'],len(set(cache.groups[i] for i in train))),seed=int(digest([config['cv_seed'],train])[:8],16))
    candidates=[]
    for k in (config['components'] if mode=='pca' else [None]):
        if mode=='pca' and any(k>cache.pca([train[i] for i in f['train']])['n_components'] for f in relative): continue
        for alpha in config['alphas']:
            loss=0.; n=0
            for f in relative:
                a=[train[i] for i in f['train']]; b=[train[i] for i in f['test']]
                p=cache.operator(mode,a,b,k,alpha)@y[f['train']]
                loss+=float(np.abs(p-y[f['test']]).sum()); n+=len(b)
            candidates.append(dict(k=k,alpha=alpha,mae=loss/n))
    if not candidates: raise ValueError('No train-only estimable parameter candidate')
    chosen=min(candidates,key=lambda r:r['mae'])
    x=cache.predictors(mode,train,chosen['k'])
    ridge=fit_ridge(x[train],y,alpha=chosen['alpha'],minimum_count=0)
    pred=predict_ridge(ridge,x[test])
    model=dict(mode=mode,k=chosen['k'],alpha=chosen['alpha'],training_indices=train,test_indices=test,training_outcome_groups=[cache.groups[i] for i in train],tuning=candidates,ridge=ridge)
    if mode=='pca': model['pca']=jsonable(cache.pca(train))
    return pred,model


def replay_model(cache,model,test):
    if model['mode']=='training_mean': return np.repeat(model['intercept'],len(test))
    if model['mode']=='pca':
        pca=model['pca']; x=(cache.mean-np.asarray(pca['mean']))@np.asarray(pca['axes'])[:model['k']].T
    else: x=cache.predictors(model['mode'],model['training_indices'],model['k'])
    return predict_ridge(model['ridge'],x[test])
