"""Acceptance contracts written before implementation (see RED_GREEN.md)."""
import inspect
import json
import numpy as np
import pytest

from utility_luna_transfer import inputs, statistics, generation, inference, workflow


def test_roster_bijection():
    d=inputs.load()
    assert len(d.crosswalk)==510 and len({r['id'] for r in d.crosswalk})==510
    assert len(d.ids)==180 and len(set(d.ids[:60])&set(d.ids[60:]))==0
    assert len(d.features)==2827 and (d.owner<60).sum()==944
    assert {r['split'] for r in d.crosswalk}=={'D60','V120','other'}


def test_frozen_predictions(monkeypatch):
    import feature_space_pilot.utility_validation.method_appendix.modeling as m
    monkeypatch.setattr(m,'final_predict',lambda *a,**k:pytest.fail('refitting forbidden'))
    d=inputs.load()
    result=inputs.replay(d)
    assert max(result.values())<1e-9


def test_ranking_invariance():
    y=np.array([3.,1.,4.,2.]);p=np.array([4.,2.,3.,1.])
    assert statistics.rank_scores(y,p)==statistics.rank_scores(8+3*y,10+2*p)
    with pytest.raises(ValueError,match='positive'):
        statistics.positive_affine([1,2,3],[3,2,1])


def test_split_leakage():
    assert 'v120_targets' not in inspect.signature(workflow.train_predict).parameters
    d=inputs.load();c=d.cache(development_only=True)
    p=c.pca(list(range(30)))
    assert set(c.owner[p['training_feature_indices']])<=set(range(30))
    with pytest.raises(ValueError):workflow.train_predict(d.cache(),np.zeros(180),'mean')


def test_native_pooling():
    rows=[dict(job_id='j',index=0,text='same'),dict(job_id='j',index=1,text='same')]
    inputs.unique_occurrences(rows)
    with pytest.raises(ValueError):inputs.unique_occurrences(rows+[rows[0]])
    assert np.allclose(inputs.native_mean([[1.,0.],[1.,0.],[0.,1.]]),[2/3,1/3])
    with pytest.raises(ValueError):inputs.baseline_records([dict(variant='continue',run=1)])


def test_pairwise_orientation():
    e=dict(a=0,b=1,count_A=12,count_B=7,n_valid=19,n_invalid=1,n_original=10,n_flipped=10,is_pseudolabel=False)
    rows,s=statistics.pairs([e],{0:2.,1:1.})
    assert s['correct']==1 and s['n_invalid']==1 and s['covered_edges']==1
    e2=dict(e,a=1,b=0,count_A=7,count_B=12)
    assert statistics.pairs([e2],{0:2.,1:1.})[1]['correct']==1
    assert statistics.pairs([dict(e,count_A=10,count_B=10,n_valid=20,n_invalid=0)],{0:1.,1:2.})[1]['resolved_edges']==0
    assert statistics.pairs([dict(e,is_pseudolabel=True)],{0:1.,1:2.})[1]['covered_edges']==0
    assert statistics.pairs([e],{0:2.})[1]['covered_edges']==0


def test_source_versus_observed_only():
    d=inputs.load()
    assert set(d.targets)=={'source_augmented','observed_only'}
    assert not np.array_equal(d.targets['source_augmented'],d.targets['observed_only'])
    assert d.target_hashes['source_augmented']!=d.target_hashes['observed_only']


def test_generation_idempotency_budget(tmp_path):
    b=generation.Journal(tmp_path,cap=200,approved=200,live=False)
    with pytest.raises(ValueError):b.reserve('j',.01)
    b=generation.Journal(tmp_path,cap=200,approved=200,live=True)
    b.reserve('j',.01)
    with pytest.raises(ValueError):b.reserve('j',.01)
    with pytest.raises(ValueError):b.reserve('large',201)
    b.finish('j',.002,dict(output_tokens=1))
    assert b.report()['settled_usd']==.002
    with pytest.raises(ValueError):b.reserve('j',.01)
    o=dict(outcome_id='x',outcome_text='A person swims.',utility=99,rank=1,source_category='secret')
    j=generation.make_job(o,1)
    assert 'secret' not in json.dumps(j['payload']) and '99' not in json.dumps(j['payload'])
    assert j==generation.make_job(o,1) and j['job_id']!=generation.make_job(o,2)['job_id']


def test_final_model_replay():
    d=inputs.load();m=inputs.read(inputs.SEMANTIC/'validation/final_models/mpnet_baseline_mean.json')
    p=inference.score_vectors(m,d.features,d.owner,d.text)
    from feature_space_pilot.utility_validation.method_appendix.modeling import replay_model
    assert np.max(np.abs(p-replay_model(d.cache(),m,list(range(180)))))<1e-12
    with pytest.raises(ValueError):inference.validate_features({'features':['unstructured']})


def test_preservation(tmp_path):
    p=tmp_path/'old';p.write_text('negative result')
    manifest={str(p):inputs.sha(p)}
    assert inputs.verify_files(manifest)==1
    p.write_text('changed')
    with pytest.raises(ValueError):inputs.verify_files(manifest)
