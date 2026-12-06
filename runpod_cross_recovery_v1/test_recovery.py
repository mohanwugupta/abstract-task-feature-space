import pytest
from .validation_patch import check_swaps

def fixture():
    edges=[dict(pair_id=str(i),a=str(i),b=str(i+1)) for i in range(25)]
    def infer(model,tok,edges,index,cap,micro,device):
        # Deterministic simulation of shape-dependent low-precision rounding.
        n=len({e[k] for e in edges for k in ['a','b']})
        return [dict(delta=(int(e['a'])-int(e['b']))*(1+n*.001)) for e in edges]
    pred=infer(None,None,edges,None,256,4,'cpu')
    return edges,infer,pred

def test_same_full_population_preserves_batch_shapes():
    edges,infer,pred=fixture()
    error,diagnostic=check_swaps(None,None,edges,None,dict(max_length=256,microbatch_edges=4),pred,'cpu',infer)
    assert error==0
    assert diagnostic['original_subset_error']>1e-5
    assert diagnostic['checked_pairs']==len(edges)

def test_real_antisymmetry_failure_still_rejected():
    edges,infer,pred=fixture()
    def broken(*args):return [dict(delta=1.) for e in args[2]]
    with pytest.raises(ValueError,match='antisymmetry'):
        check_swaps(None,None,edges,None,dict(max_length=256,microbatch_edges=4),pred,'cpu',broken)

from luna_pairwise_cross_encoder.tests.test_contract import tiny
@pytest.mark.parametrize('arch',['independent','cross'])
def test_actual_tiny_modernbert_full_population(tiny,arch):
    import torch
    from luna_pairwise_cross_encoder.models import ChoiceEncoder
    from luna_pairwise_cross_encoder.train import infer
    encoder,tok=tiny
    model=ChoiceEncoder(encoder,arch,seed=11,order_supported=True)
    index={str(i):dict(text=f'A person gains {i+1} dollars.') for i in range(26)}
    edges=[dict(pair_id=str(i),a=str(i),b=str(i+1)) for i in range(25)]
    cfg=dict(max_length=256,microbatch_edges=4)
    pred=infer(model,tok,edges,index,256,4,'cpu')
    error,d=check_swaps(model,tok,edges,index,cfg,pred,'cpu',infer)
    assert error<=1e-5 and d['checked_pairs']==25

def test_recovery_budget_keeps_prior_costs_and_short_window():
    from .control import budget
    c=dict(total_cap=20,prior_reserve=3,compute_cap=2,noncompute=15,hours=2.5,max_rate=.8)
    budget(c)
    for change in [dict(total_cap=21),dict(prior_reserve=2),dict(hours=3),dict(compute_cap=3)]:
        with pytest.raises(ValueError):budget(dict(c,**change))
