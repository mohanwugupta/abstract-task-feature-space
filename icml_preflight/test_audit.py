import pytest,numpy as np
from .core import strict_parse,legacy_parse,canonical,metrics

def test_parser_refusal_and_order():
    assert legacy_parse('I cannot choose A')=='A'
    assert strict_parse('I cannot choose A')[0] is None
    assert strict_parse('A')==('A','valid')
    assert strict_parse('A','length')[0] is None
    assert canonical('A',1)==1 and canonical('A',-1)==0
    assert canonical(None,1) is None

def test_missingness_is_not_negative_response():
    e=np.zeros(4);k=np.array([0,2,1,1]);n=np.array([0,2,2,2]);a=np.array([0,0,1,1]);b=np.array([1,1,2,2]);r=metrics(e,k,n,a,b)
    assert r['valid_responses']==6 and r['log_loss']==pytest.approx(np.log(2))

def test_no_pseudolabels_or_eval_outcomes_in_transform():
    from .readout import fit,predict
    x=np.array([[0.],[1.],[2.],[10000.]])
    m=fit(x,np.array([0,0]),np.array([1,1]),np.array([1,-1]),np.array([0,0]),np.array([10,10]))
    assert m['training_ids']==[0,1] and m['mean'][0]==.5
    p=predict(m,x,np.array([2,1]),np.array([1,2]),np.array([1,-1]));assert p[0]==pytest.approx(-p[1])

def test_live_backend_is_disabled():
    from .backend import LiveBackend
    with pytest.raises(RuntimeError,match='AUDIT ONLY'):LiveBackend().generate()

def test_graph_balanced_excludes_reserved_and_has_no_duplicates():
    from .graphs import balanced
    e=balanced(20,75,{(0,1),(2,3),(1,4)},17)
    assert len(set(e))==75 and not set(e)&{(0,1),(2,3),(1,4)}
    d=np.bincount(np.array(e).ravel(),minlength=20)
    assert d.max()-d.min()<=1

def test_nested_missing_slots():
    from .readout import arrays
    e=[dict(a=0,b=1,pair_id='0_1',slots=[[None]*9+[1],[0]*10])]
    assert arrays(e,10,42)[4].sum()==11
    assert arrays(e,1,42)[4].sum()<=2
    assert arrays(e,2,42)[4].sum()>=arrays(e,1,42)[4].sum()

def test_stub_fixtures(tmp_path):
    import os
    from pathlib import Path
    from .backend import fixtures
    root=os.environ.get('ICML_SOURCE_ROOT')
    if not root:pytest.skip('Explicit data-bearing source root required')
    result=fixtures(Path(root),tmp_path)
    assert len(result)==6 and all(r['status']=='PASS' for r in result)

def test_frozen_luna_replay_independently(tmp_path):
    import os
    from pathlib import Path
    from .data import prepare
    from .replay import run
    root=os.environ.get('ICML_SOURCE_ROOT')
    if not root:pytest.skip('Explicit data-bearing source root required')
    d=prepare(Path(root),tmp_path);r=run(Path(root),tmp_path,d)
    assert r['max_metric_error']<1e-10 and len(r['metrics'])==18
    assert r['both_unseen_edges']==203 and r['factorial_valid']==11988

def test_stable_extreme_losses():
    r=metrics(np.array([-1000.,1000.]),np.array([1,0]),np.array([1,1]),np.array([0,0]),np.array([1,1]))
    assert np.isfinite(r['log_loss']) and r['log_loss']==pytest.approx(1000.)
