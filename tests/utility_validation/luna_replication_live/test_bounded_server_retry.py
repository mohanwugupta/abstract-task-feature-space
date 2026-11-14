import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest


def module():
    p=Path('artifacts/utility_engineering_luna_replication_v3/background_20261113/server_retry.py')
    spec=importlib.util.spec_from_file_location('server_retry',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_only_explicit_unreturned_server_errors_are_eligible():
    m=module();r=dict(status='uncertain',error_class='InternalServerError',http_status=520,usage=None,cost_usd=None)
    assert m.eligible(r)
    assert not m.eligible(dict(r,raw_text='A'))
    assert not m.eligible(dict(r,response_id='response'))
    assert not m.eligible(dict(r,http_status=200))
    assert not m.eligible(dict(r,error_class='APIConnectionError'))


def test_bounded_retry_reuses_an_accepted_attempt_and_never_resends_it(monkeypatch,tmp_path):
    m=module();monkeypatch.setattr(m,'authorize',lambda *a,**kw:'gpt-6-luna');monkeypatch.setattr(m,'validate_job',lambda *a:None);monkeypatch.setattr(m,'delay',lambda *a:None)
    from utility_engineering_replication.common import freeze
    policy=tmp_path/'policy.json';freeze(policy,dict(max_attempts_per_logical_sample=5))
    job=dict(job_id='logical',phase='main',batch='018',payload=dict(model='gpt-6-luna',messages=['original']),a=0,b=1,direction='original',repetition=0)
    data={'logical':dict(status='uncertain',error_class='InternalServerError',http_status=520,usage=None,cost_usd=None)};calls=[]
    def delegate(c,j,journal,a,**kw):
        key=j['job_id']
        if key=='logical':raise ValueError('server')
        if key not in data:calls.append(key);data[key]=dict(job_id=key,status='received',raw_text='A',request=j,cost_usd=.00001)
        return data[key]
    journal=SimpleNamespace(result=lambda k:data.get(k),state=lambda k:'complete' if k in data and k!='logical' else 'unknown' if k=='logical' else None)
    engine=SimpleNamespace(dispatch=delegate);m.install(engine,tmp_path,policy)
    first=engine.dispatch({},job,journal,{},api=None);second=engine.dispatch({},job,journal,{},api=None)
    assert first==second and len(calls)==1 and first['request']['payload']==job['payload']
    assert data['logical']['status']=='uncertain'


def test_repeated_server_failures_stop_at_source_five_attempts(monkeypatch,tmp_path):
    m=module();monkeypatch.setattr(m,'authorize',lambda *a,**kw:'gpt-6-luna');monkeypatch.setattr(m,'validate_job',lambda *a:None);monkeypatch.setattr(m,'delay',lambda *a:None)
    from utility_engineering_replication.common import freeze
    policy=tmp_path/'policy.json';freeze(policy,dict(max_attempts_per_logical_sample=5))
    data={};calls=[]
    def failed(c,j,journal,a,**kw):
        calls.append(j['job_id']);data[j['job_id']]=dict(status='uncertain',error_class='InternalServerError',http_status=520,usage=None,cost_usd=None);raise ValueError('server failure')
    engine=SimpleNamespace(dispatch=failed);m.install(engine,tmp_path,policy)
    with pytest.raises(ValueError):engine.dispatch({},dict(job_id='logical',phase='main',payload={}),SimpleNamespace(result=lambda k:data.get(k)),{})
    assert len(calls)==len(set(calls))==5
