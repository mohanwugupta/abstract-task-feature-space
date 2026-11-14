from pathlib import Path
import numpy as np
import pytest

from feature_space_pilot.io import digest
from feature_space_pilot.utility_validation.storage import freeze
from feature_space_pilot.utility_validation.method_appendix.core import read
from feature_space_pilot.utility_validation.method_appendix import live,modeling


def test_registered_real_ids_and_native_count_are_immutable_and_target_free():
    out=Path('artifacts/utility_method_appendix_v2')
    if not (out/'audit/split.json').exists(): pytest.skip('Local empirical artifacts not distributed with source checkout')
    split=read(out/'audit/split.json'); inv=read(out/'audit/native_inventory.json')
    assert len(inv['features'])==944 and len(inv['outcomes'])==60
    assert set(split['screen'])<=set(split['development']) and len(split['screen'])==24
    assert not set(split['development'])&set(split['validation']) and len(split['validation'])==120
    assert not {split['dependency_groups'][i] for i in split['development']}&{split['dependency_groups'][i] for i in split['validation']}
    assert digest(split)==read(out/'audit/registration.json')['split_hash']
    assert split['uses_utilities'] is False
    assert not any('utility' in k for o in inv['outcomes'] for k in o)


def test_unknown_transport_retains_reservation_and_never_retries(tmp_path,monkeypatch):
    for name,value in [('registration',{}),('measurement',{}),('split',{'validation':[]})]: freeze(tmp_path/'audit'/f'{name}.json',value)
    freeze(tmp_path/'semantic_review/rubric.json',{})
    monkeypatch.setattr(live,'credentials',lambda:'not-a-real-secret')
    calls=[]
    def request(payload,**kwargs):
        calls.append(kwargs['endpoint'] if 'endpoint' in kwargs else '/responses')
        if calls[-1]=='/responses/input_tokens': return {'input_tokens':10}
        raise TimeoutError('unknown billed usage')
    monkeypatch.setattr(live,'request',request)
    c=dict(output_root=str(tmp_path),budget_cap=150,stage_caps={'screening':25},max_attempts=2,prices={'gpt-6-luna':dict(input=.1,cached=.01,cache_write=.125,output=.5)},price_verified_at='2026-11-11')
    j=live.make_feature_job(dict(outcome_id='x',outcome_text='A whale survives.'),'C8',1)
    p=live.preflight(c,'screening',[j])
    with pytest.raises(ValueError,match='stopped'):
        live.execute(c,p,execute_live=True,preflight_hash=p['hash'],workers=1)
    assert calls.count('/responses')==1
    b=live.Book(tmp_path,150,c['stage_caps']); assert b.report()['reserved']==p['upper_bound_usd']
    with pytest.raises(ValueError): live.execute(c,p,execute_live=True,preflight_hash=p['hash'],workers=1)
    assert calls.count('/responses')==1


def test_null_mae_and_tail_probability_are_separate_known_definitions():
    from feature_space_pilot.utility_validation.embedding_pca.prediction import nested_cv
    rng=np.random.default_rng(15); e=rng.normal(size=(24,4)); owner=np.repeat(np.arange(12),2); text=rng.normal(size=(12,4)); groups=[str(i//2) for i in range(12)]
    c=modeling.Cache(e,owner,text,groups,max_k=2)
    r=nested_cv(c,np.arange(12.),mode='pca',ks=[2],alphas=[1],inner_splits=3,permutations=3,seed=1)
    assert r['permutation_summary']['null_mean_mae']==pytest.approx(np.mean([m['mae'] for m in r['null_metrics']]))
    expected=(1+sum(m['mae']<=r['metrics']['mae']+1e-12 for m in r['null_metrics']))/4
    assert r['permutation_summary']['permutation_tail_p_mae']==expected
