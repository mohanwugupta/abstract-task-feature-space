import json
import numpy as np
import pytest
from utility_luna_transfer import production,inference


def test_production_gate_requires_every_original_receipt(tmp_path):
    with pytest.raises(ValueError,match='510'):
        production.validate_coverage([dict(id=i,status='complete') for i in range(509)])
    with pytest.raises(ValueError):
        production.validate_coverage([dict(id=i,status='unknown') for i in range(510)])


def test_production_cv_is_category_local():
    from feature_space_pilot.utility_validation.method_appendix.modeling import Cache
    rng=np.random.default_rng(2);text=rng.normal(size=(9,4));e=rng.normal(size=(18,4));owner=np.repeat(np.arange(9),2);groups=np.repeat(['a','b','c'],3)
    cache=Cache(e,owner,text,groups,max_k=2)
    model,pred=production.fit(cache,np.arange(9.),'mean',components=[2],alphas=[.1,1])
    assert model['selection_protocol']=='leave-one-source-category-out training CV'
    assert len(model['cv_folds'])==3
    for f in model['cv_folds']:
        assert set(groups[f['train']]).isdisjoint(groups[f['test']])
    assert np.allclose(pred,inference.score_vectors(model,e,owner,text))


def test_offline_predict_outcomes_without_labels_or_network(tmp_path,monkeypatch):
    from utility_luna_transfer.inputs import freeze
    model=dict(mode='mean',ridge=dict(active=[True,True],mean=[0.,0.],scale=[1.,1.],weights=[1.,2.],intercept=1.))
    freeze(tmp_path/'model.json',model)
    monkeypatch.setattr(inference,'encode_local',lambda texts,bundle:np.array([[1.,0.] for _ in texts]))
    rows=[dict(description='A person swims.',generations=[dict(outcome_id='x',features=[dict(proposition='involves swimming')]),dict(outcome_id='x',features=[])])]
    result=inference.predict_outcomes(rows,tmp_path,model_name='model',comparison_set=[])
    assert result[0]['utility_score']==2 and result[0]['rank']==1
    assert result[0]['fallback']==False
    with pytest.raises(ValueError):inference.predict_outcomes([dict(description='bad',generations=[])],tmp_path,model_name='model')
