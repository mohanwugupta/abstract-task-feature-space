import pytest
from .control import budget,owned,request_for

def test_budget_and_exact_ownership():
    c=dict(total_cap=5,compute_cap=2,noncompute=3,hours=2,max_rate=1,name='unique',pod_id=None)
    budget(c);assert owned(dict(id='new',name='unique'),c)
    assert not owned(dict(id='other',name='another'),c)
    with pytest.raises(ValueError):budget(dict(c,total_cap=4))
    with pytest.raises(ValueError):budget(dict(c,max_rate=float('nan')))
    c['pod_id']='one';assert not owned(dict(id='two',name='unique'),c)

def test_ssh_request_contains_only_public_key_and_single_gpu():
    r=request_for('unique','NVIDIA RTX A5000','ssh-ed25519 PUBLIC_TEST_ONLY')
    assert r['gpu']['count']==1 and r['ports']==['22/tcp']
    assert set(r['env'])=={'PUBLIC_KEY'} and r['startSsh'] is True
    assert 'RUNPOD_API_KEY' not in r['env']
