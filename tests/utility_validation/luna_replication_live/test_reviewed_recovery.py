import importlib.util
from pathlib import Path
from types import SimpleNamespace
import json
import pytest

BASE=Path('artifacts/utility_engineering_luna_replication_v3')


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_missing_sample_recovery_preserves_old_liability_and_never_rebills_accepted(monkeypatch,tmp_path):
    m=module('reviewed_recovery',BASE/'recovery_20261113/reviewed_recovery.py')
    chat=module('recovery_chat_fixture',BASE/'runtime/chat_transport.py')
    import utility_engineering_replication.transport as core
    from utility_engineering_replication.common import read,digest,freeze,file_hash
    from utility_engineering_replication.budget import Journal
    from utility_engineering_replication.upstream import load,roster
    monkeypatch.setattr(core,'payload',chat.payload)
    c=read('configs/utility_engineering_luna_replication_v3.json');c['output_root']=str(tmp_path)
    freeze(tmp_path/'preflight/model_catalog.json',dict(retrievals={'gpt-6-luna':dict(model=dict(id='gpt-6-luna'))}))
    a=dict(authorized_by='user',phase='pilot',run_id=c['run_id'],model_id='gpt-6-luna',budget_usd=1.,approval_record='Synthetic fixture, no real paid execution',config_hash=digest(c),prices=dict(input=.1,cached_input=.01,output=.5),price_source_url='https://developers.openai.com/api/docs/models/gpt-6-luna')
    g=load().graph([dict(id=r['id'],description=r['description']) for r in roster()[:3]])
    job=core.jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='test')[0]
    j=Journal(tmp_path/'j.sqlite',cap=1.);j.reserve(job['job_id'],chat.bound(job,a['prices']),job);j.mark_sent(job['job_id'])
    failed=dict(job_id=job['job_id'],request=job,status='uncertain',error_class='APIConnectionError',usage=None,cost_usd=None)
    j.finish(job['job_id'],failed,cost=None);p=tmp_path/'receipts'/job['job_id']/'response.json';freeze(p,failed)
    review=dict(reviewed_jobs=[dict(logical_job_id=job['job_id'],raw_receipt_sha256=file_hash(p))]);reviewpath=tmp_path/'REVIEW.json';freeze(reviewpath,review)
    calls=[];body=json.dumps(dict(id='fake-recovery',model='gpt-6-luna',choices=[dict(finish_reason='stop',message=dict(content='A',refusal=None))],usage=dict(prompt_tokens=100,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0),completion_tokens_details=dict(reasoning_tokens=0))))
    def create(**kw):calls.append(kw);return SimpleNamespace(text=body,status_code=200,headers={'x-request-id':'fake'})
    api=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    engine=SimpleNamespace(dispatch=chat.dispatch);m.install(engine,c,reviewpath)
    r=engine.dispatch(c,job,j,a,api=api);again=engine.dispatch(c,job,j,a,api=api)
    assert r==again and len(calls)==1 and r['job_id']!=job['job_id']
    assert j.state(job['job_id'])=='unknown' and j.report()['reserved']>0 and j.report()['settled']>0
    assert file_hash(p)==review['reviewed_jobs'][0]['raw_receipt_sha256']
    assert r['request']['payload']==job['payload'] and r['parsed']=='A'
    with pytest.raises(ValueError):engine.dispatch(c,job,j,None,api=api)
    assert len(calls)==1


def test_attempt_identity_is_deterministic_and_does_not_change_prompt():
    m=module('reviewed_recovery_identity',BASE/'recovery_20261113/reviewed_recovery.py')
    job=dict(job_id='logical',batch='017',phase='main',payload=dict(model='gpt-6-luna',messages=['original']),a=0,b=1,repetition=4,direction='flipped')
    first=m.attempt_job(job,'review-hash');again=m.attempt_job(job,'review-hash')
    assert first==again and first['payload']==job['payload'] and first['job_id']!=job['job_id']
    assert first['recovery_of_job_id']=='logical'
