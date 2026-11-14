import json
import pytest

from feature_space_pilot.utility_validation.method_appendix import live


def job():
    return live.make_feature_job({'outcome_id':'x','outcome_text':'Five whales survive.'},'C8',1)


def test_exact_native_contract_and_long_independent():
    j=job()
    assert j['payload']['max_output_tokens']==1200
    assert j['payload']['reasoning']=={'effort':'low'}
    assert 'temperature' not in j['payload'] and 'seed' not in j['payload']
    assert 'up to eight' in j['payload']['input'][1]['content']
    long=live.make_feature_job({'outcome_id':'x','outcome_text':'Five whales survive.'},'C16',1)
    assert 'up to sixteen' in long['payload']['input'][1]['content']
    assert long['job_id']!=j['job_id']
    with pytest.raises(ValueError):
        live.make_feature_job({'outcome_id':'x','outcome_text':'text'},'continue',1)


def test_settlement_uses_cache_and_reasoning_not_double_billed():
    usage={'input_tokens':1000,'input_tokens_details':{'cached_tokens':100,'cache_write_tokens':200},'output_tokens':300,'output_tokens_details':{'reasoning_tokens':150}}
    assert live.actual_cost(usage,{'input':.1,'cached':.01,'cache_write':.125,'output':.5}) == pytest.approx(.000246)
    with pytest.raises(ValueError,match='usage'):
        live.actual_cost({'input_tokens':5}, {'input':.1,'cached':.01,'cache_write':.125,'output':.5})


def test_atomic_stage_reservation_pending_and_replay(tmp_path):
    book=live.Book(tmp_path,150,{'screening':25})
    book.reserve_stage('p',[{'job_id':'a','bound':2},{'job_id':'b','bound':3}],'screening')
    assert book.report()['reserved']==5
    with pytest.raises(ValueError): book.reserve_stage('q',[{'job_id':'a','bound':2}],'screening')
    book.settle('a',.5,{'input_tokens':1,'output_tokens':1})
    assert book.report()['accounted']==3.5
    with pytest.raises(ValueError): book.settle('a',.5,{})


def test_dry_run_never_credentials_or_transport(tmp_path,monkeypatch):
    monkeypatch.setattr(live,'credentials',lambda:pytest.fail('dry run accessed credentials'))
    c={'output_root':str(tmp_path),'budget_cap':150,'stage_caps':{'screening':25},'max_attempts':2,'prices':{'gpt-6-luna':{'input':.1,'cached':.01,'cache_write':.125,'output':.5}},'price_verified_at':'2026-11-11'}
    p=live.preflight(c,'screening',[job()])
    assert p['n_jobs']==1 and p['max_attempts']==2
    assert not (tmp_path/'budget/ledger.jsonl').exists()
    with pytest.raises(ValueError,match='execute-live'):
        live.execute(c,p,execute_live=False,preflight_hash=p['hash'])


def test_count_endpoint_uses_only_supported_fields():
    payload=job()['payload']
    counted=live.count_payload_fields(payload)
    assert counted['input']==payload['input']
    assert 'max_output_tokens' not in counted
    assert 'service_tier' not in counted
    assert 'store' not in counted


def test_unknown_cache_price_fails_before_dispatch(tmp_path):
    c={'output_root':str(tmp_path),'budget_cap':150,'stage_caps':{'screening':25},'max_attempts':2,'prices':{'gpt-6-luna':{'input':.1,'cache_write':.125,'output':.5}},'price_verified_at':'2026-11-11'}
    with pytest.raises(ValueError,match='cache'):
        live.preflight(c,'screening',[job()])
