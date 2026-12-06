import json
from pathlib import Path
import numpy as np
import pytest
from reward_model_baselines_fp32_v2.adapter import messages,extract_logits,render
from reward_model_baselines_fp32_v2.fit_calibration import fit_logistic,probability,edge_weights,load_training
from reward_model_baselines_fp32_v2.evaluate import pair_metrics,category_multiplicity,require_seal
from reward_model_baselines_fp32_v2.score_outcomes import ReceiptStore,require_authorization


def test_two_verbatim_frames_no_system_or_generation():
    text='You do not lose €2.50. Five whales survive.'
    for framing in ['P_neutral','P_value']:
        m=messages(text,framing)
        assert [x['role'] for x in m]==['user','assistant']
        assert m[-1]['content']==text
    with pytest.raises(ValueError):messages(text,'optimized_on_factorial')
    class Tokenizer:
        bos_token_id=1;pad_token_id=0
        def apply_chat_template(self,m,**kw):
            assert kw==dict(tokenize=True,add_generation_prompt=False)
            return [1,5,6,7]
        def decode(self,ids,**kw):return 'complete'
    assert render(Tokenizer(),text,'P_neutral',4)['input_ids']==[1,5,6,7]
    with pytest.raises(ValueError):render(Tokenizer(),text,'P_neutral',3)


def test_only_raw_finite_scalar_classification_logits():
    x=np.array([[-3.2],[4.1]],dtype=np.float32)
    assert extract_logits(x,2)==pytest.approx([-3.2,4.1])
    for x in [np.zeros((2,2)),np.zeros(2),np.array([[np.nan],[1.]]),np.array([[np.inf],[1.]])]:
        with pytest.raises(ValueError):extract_logits(x,2)


def toy():
    rr=[]
    for a,b,d in [(0,1,-2.),(0,2,-1.),(1,2,1.),(0,3,-3.)]:
        for q in [-1,1]:
            p=probability(d,1.8,.25,q)
            rr.append(dict(pair=f'{a}_{b}',a=a,b=b,q=q,k=round(1000*p),n=1000,split='train'))
    return rr


def test_binomial_fit_and_choice_symmetry():
    rr=toy();scores=np.array([0.,2.,1.,3.])
    m=fit_logistic(rr,scores,1e-8)
    assert m['beta']==pytest.approx(1.8,abs=.03)
    assert m['gamma']==pytest.approx(.25,abs=.03)
    for q in [-1,0,1]:assert probability(2.,m['beta'],m['gamma'],q)+probability(-2.,m['beta'],m['gamma'],-q)==pytest.approx(1.)
    assert probability(0.,2.,3.,0)==.5
    neg=fit_logistic(rr,-scores,1e-8);assert neg['beta']<0
    assert np.allclose(edge_weights(rr),np.full(8,1/8))


def test_source_only_loader_rejects_evaluation_or_pseudolabels(tmp_path):
    p=tmp_path/'SOURCE_TRAIN.json';p.write_text(json.dumps(dict(role='source_train',rows=toy())))
    assert len(load_training(p))==8
    for role in ['source_reserved','factorial','utilities','pseudolabel']:
        p.write_text(json.dumps(dict(role=role,rows=toy())))
        with pytest.raises(ValueError):load_training(p)
    p.write_text(json.dumps(dict(role='source_train',rows=[dict(toy()[0],split='holdout')])))
    with pytest.raises(ValueError):load_training(p)


def test_physical_order_and_family_units():
    r=pair_metrics([dict(k=9,n=10),dict(k=0,n=9)],.5)
    assert r['rate']==.45 and r['loss']==pytest.approx(np.log(2)) and r['brier']==.25
    assert pair_metrics([dict(k=0,n=0),dict(k=1,n=10)],.5)['loss'] is None
    assert category_multiplicity(np.array([2,3]),0,0)==2
    assert category_multiplicity(np.array([2,3]),0,1)==6


def test_test_labels_blocked_without_a_fitted_seal(tmp_path):
    with pytest.raises(ValueError):require_seal(tmp_path)


def test_receipt_resume_never_reexecutes_unknown_or_completed(tmp_path):
    s=ReceiptStore(tmp_path,dict(config='fixed'))
    s.begin('job1',dict(input_sha='a'))
    with pytest.raises(ValueError):s.begin('job1',dict(input_sha='a'))
    s.complete('job1',dict(status='ok',reward_raw=-2.5))
    assert ReceiptStore(tmp_path,dict(config='fixed')).get('job1')['reward_raw']==-2.5
    with pytest.raises(ValueError):ReceiptStore(tmp_path,dict(config='different'))


def test_no_live_authorization_is_inferred_from_api_key(monkeypatch):
    monkeypatch.setenv('RUNPOD_API_KEY','synthetic-not-real')
    with pytest.raises(ValueError):require_authorization(None,'pilot','model')
