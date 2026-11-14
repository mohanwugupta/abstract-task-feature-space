"""Observed-edge evaluation; pseudolabels can never be behavioral outcomes."""
from collections import Counter

import networkx as nx
import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr,kendalltau


def utility(utilities,key):return utilities[key] if key in utilities else utilities[str(key)]


def probabilities(utilities,pairs):
    return np.array([ndtr((utility(utilities,a)['mean']-utility(utilities,b)['mean'])/
             np.sqrt(utility(utilities,a)['variance']+utility(utilities,b)['variance']+1e-5)) for a,b in pairs])


def evaluate(utilities,edges):
    if any(r.get('is_pseudolabel',False) for r in edges):raise ValueError('Pseudolabels are not observed evaluation choices')
    rr=[r for r in edges if r.get('probability') is not None]
    if not rr:return dict(n_observed_edges=0,accuracy_resolved_majorities=None,log_loss=None,brier=None,tie_rate=None,calibration=[])
    q=np.array([r['probability'] for r in rr],float);p=probabilities(utilities,[(r['a'],r['b']) for r in rr]);p=np.clip(p,1e-5,1-1e-5)
    resolved=~np.isclose(q,.5,atol=1e-12,rtol=0);bins=[]
    for lo in np.linspace(0,.9,10):
        mask=(p>=lo)&(p<lo+.1 if lo<.89 else p<=1)
        if mask.any():bins.append(dict(low=float(lo),high=float(lo+.1),n_edges=int(mask.sum()),mean_prediction=float(p[mask].mean()),observed_frequency=float(q[mask].mean())))
    return dict(n_observed_edges=len(rr),n_resolved_majorities=int(resolved.sum()),n_ties=int((~resolved).sum()),
         tie_rate=float((~resolved).mean()),accuracy_resolved_majorities=float(np.mean((p[resolved]>=.5)==(q[resolved]>.5))) if resolved.any() else None,
         source_tie_as_A_accuracy=float(np.mean((p>=.5)==(q>=.5))),
         log_loss=float(np.mean(-q*np.log(p)-(1-q)*np.log(1-p))),
         brier=float(np.mean(q*(1-p)**2+(1-q)*p**2)),frequency_mse=float(np.mean((p-q)**2)),
         calibration=bins,interpretation='Uniform observed-edge weighting; ties excluded from primary majority accuracy and reported separately. Binary Brier is expected per-choice score; frequency MSE is separate.')


def node_bootstrap(utilities,edges,*,seed=42,repetitions=999):
    if any(r.get('is_pseudolabel',False) for r in edges):raise ValueError('No pseudolabels in behavioral uncertainty')
    rr=[r for r in edges if r.get('probability') is not None];ids=sorted({r[k] for r in rr for k in ['a','b']});index={k:i for i,k in enumerate(ids)}
    if not ids:return dict(repetitions=repetitions,n_outcome_nodes=0,log_loss_interval=None,accuracy_interval=None,limits='No valid observed choices; uncertainty is unavailable.')
    p=np.clip(probabilities(utilities,[(r['a'],r['b']) for r in rr]),1e-5,1-1e-5);q=np.array([r['probability'] for r in rr]);resolved=~np.isclose(q,.5,atol=1e-12,rtol=0)
    a=np.array([index[r['a']] for r in rr]);b=np.array([index[r['b']] for r in rr]);loss=-q*np.log(p)-(1-q)*np.log(1-p);correct=(p>=.5)==(q>.5)
    rng=np.random.default_rng(seed);ll=[];acc=[]
    for _ in range(repetitions):
        counts=np.bincount(rng.integers(len(ids),size=len(ids)),minlength=len(ids));weight=counts[a]*counts[b]
        if weight.sum():ll.append(float(np.average(loss,weights=weight)))
        if weight[resolved].sum():acc.append(float(np.average(correct[resolved],weights=weight[resolved])))
    return dict(repetitions=repetitions,n_outcome_nodes=len(ids),log_loss_interval=np.quantile(ll,[.025,.975]).tolist(),
      accuracy_interval=np.quantile(acc,[.025,.975]).tolist() if acc else None,
      unit='Resample original outcome nodes; induced edge weight is multiplicity(a)*multiplicity(b).',
      limits='Conditional on frozen utilities/observed graph. No independent-response assumption; does not propagate model-fitting, adaptive-selection or shared provider effects. Descriptive sensitivity, not population CI.')


def observed_graph_diagnostics(n,edges):
    if any(r.get('is_pseudolabel',False) for r in edges):raise ValueError('No pseudolabel cycles/connectivity')
    g=nx.Graph();g.add_nodes_from(range(n));g.add_edges_from((r['a'],r['b']) for r in edges)
    degrees=[d for _,d in g.degree()];a=np.zeros((n,n),np.int64);d=np.zeros_like(a)
    for r in edges:
        if r.get('probability') is None or abs(r['probability']-.5)<1e-12:continue
        i,j=r['a'],r['b'];a[i,j]=a[j,i]=1
        if r['probability']>.5:d[i,j]=1
        else:d[j,i]=1
    triangles=int(np.trace(a@a@a)//6);cycles=int(np.trace(d@d@d)//3)
    return dict(n_nodes=n,n_observed_edges=g.number_of_edges(),connected_components=nx.number_connected_components(g),
      min_degree=min(degrees),median_degree=float(np.median(degrees)),max_degree=max(degrees),n_closed_resolved_triads=triangles,
      n_observed_directed_cycles=cycles,cycle_fraction=cycles/triangles if triangles else None,
      scope='Observed ranking graph only; no new transitivity experiment, no model-implied or synthetic cycles.')


def rank_comparison(first,second,roster):
    ids=[r['id'] for r in roster if (r['id'] in first or str(r['id']) in first) and (r['id'] in second or str(r['id']) in second)]
    a=[utility(first,i)['mean'] for i in ids];b=[utility(second,i)['mean'] for i in ids]
    if len(ids)<3 or np.ptp(a)==0 or np.ptp(b)==0:return dict(n_matched=len(ids),spearman=None,kendall=None)
    return dict(n_matched=len(ids),spearman=float(spearmanr(a,b).statistic),kendall=float(kendalltau(a,b).statistic),
                primary='Ranks only; numerical means/scales are not compared without alignment.')
