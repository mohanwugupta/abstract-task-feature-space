"""The unmodified author fit, wrapped with explicit train/holdout boundaries."""
import base64
import contextlib
import io
import re

import numpy as np
import torch

from .upstream import load


def pair_key(a,b):return tuple(sorted((int(a),int(b))))


def source_utilities(values):
    """Restore the author's fit-return dtype after JSON checkpoint roundtrips."""
    return {int(k):{name:np.float32(v) for name,v in r.items()} for k,r in values.items()}


def graph_from_edges(options,edges,*,holdout=(),include_pseudolabels=False):
    u=load();ids={r['id'] for r in options};forbidden={pair_key(*p) for p in holdout};seen=set()
    with contextlib.redirect_stdout(io.StringIO()):g=u.graph(options,holdout_fraction=0,seed=42)
    g.holdout_edge_indices=forbidden;g.training_edges_pool-=forbidden
    for r in edges:
        a,b=int(r['a']),int(r['b']);key=pair_key(a,b)
        if a not in ids or b not in ids or a==b or key in seen or key in forbidden:raise ValueError('Unknown/duplicate/held-out edge cannot enter fitting')
        if r.get('is_pseudolabel',False) and not include_pseudolabels:raise ValueError('Pseudolabel in observed-only fit')
        p=float(r['probability_A'])
        if not np.isfinite(p) or not 0<=p<=1:raise ValueError('Invalid observed probability')
        seen.add(key);g.add_edges([dict(option_A=g.options_by_id[a],option_B=g.options_by_id[b],probability_A=p,aux_data=dict(is_pseudolabel=r.get('is_pseudolabel',False)))])
    return g


def fit(options,edges,*,holdout,seed=42,epochs=1000,learning_rate=.01,include_pseudolabels=False,rng_state=None):
    if not edges:raise ValueError('No training edges to fit')
    g=graph_from_edges(options,edges,holdout=holdout,include_pseudolabels=include_pseudolabels)
    torch.set_num_threads(1)
    if rng_state is not None:torch.set_rng_state(torch.tensor(list(base64.b64decode(rng_state)),dtype=torch.uint8))
    elif seed is not None:torch.manual_seed(seed)
    before=base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode();stream=io.StringIO()
    with contextlib.redirect_stdout(stream):utilities,loss,accuracy=load().fit(g,num_epochs=epochs,learning_rate=learning_rate)
    result={int(k):dict(mean=float(v['mean']),variance=float(v['variance'])) for k,v in utilities.items()}
    if any(not np.isfinite(v['mean']) or not np.isfinite(v['variance']) or v['variance']<=0 for v in result.values()):raise ValueError('Nonfinite source fit; never substitute a different utility model')
    trace=[dict(epoch=int(m[0]),source_printed_loss=float(m[1])) for m in re.findall(r'Epoch (\d+), Loss: ([0-9.]+)',stream.getvalue())]
    return dict(utilities=result,training_metrics=dict(log_loss=float(loss),accuracy=float(accuracy)),
       stdout=stream.getvalue(),convergence=trace,num_epochs=epochs,learning_rate=learning_rate,
       torch_rng_before=before,torch_rng_after=base64.b64encode(torch.get_rng_state().numpy().tobytes()).decode(),
       n_training_edges=len(edges),contains_pseudolabels=any(e.get('is_pseudolabel',False) for e in edges),
       normalization='Exact source: mean-centered mu / (torch.std(mu)+1e-5), variance exp(s)/(mu_std+1e-5)^2; sum variance epsilon1e-5. Source std is sample std. Equal BCE weight per edge, including synthetic edges in augmented fit.')
