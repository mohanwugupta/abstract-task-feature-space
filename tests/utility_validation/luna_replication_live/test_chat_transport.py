"""Original Chat endpoint keeps10tokens; original bodies/costs must survive."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import pytest

ROOT=Path('artifacts/utility_engineering_luna_replication_v3')


def module():
    spec=importlib.util.spec_from_file_location('luna_chat_transport',ROOT/'runtime/chat_transport.py')
    result=importlib.util.module_from_spec(spec);spec.loader.exec_module(result);return result


def test_original_prompt_and_10_token_chat_payload():
    m=module();c=json.loads(Path('configs/utility_engineering_luna_replication_v3.json').read_text())
    from utility_engineering_replication.upstream import load,roster
    rr=roster();prompt=load().template.format(option_A=rr[0]['description'],option_B=rr[1]['description']);p=m.payload(c,'gpt-6-luna',prompt)
    assert p['messages'][1]['content']==prompt and p['max_completion_tokens']==10 and p['temperature']==1
    assert p['reasoning_effort']=='none' and 'input' not in p and 'max_output_tokens' not in p


def test_chat_response_retains_exact_body_and_cached_cost(monkeypatch,tmp_path):
    m=module()
    from utility_engineering_replication.common import digest
    from utility_engineering_replication.budget import Journal
    from utility_engineering_replication.upstream import load,roster
    import utility_engineering_replication.transport as core
    monkeypatch.setattr(core,'payload',m.payload)
    c=json.loads(Path('configs/utility_engineering_luna_replication_v3.json').read_text());c['output_root']=str(tmp_path)
    (tmp_path/'preflight').mkdir();(tmp_path/'preflight/model_catalog.json').write_text(json.dumps(dict(retrievals={'gpt-6-luna':dict(model=dict(id='gpt-6-luna'))})))
    a=dict(authorized_by='user',phase='pilot',run_id=c['run_id'],model_id='gpt-6-luna',budget_usd=1,approval_record='Synthetic test, no real API',config_hash=digest(c),prices=dict(input=.1,cached_input=.01,output=.5),price_source_url='https://developers.openai.com/api/docs/models/gpt-6-luna')
    rr=roster()[:3];g=load().graph([dict(id=r['id'],description=r['description']) for r in rr]);job=core.jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='test')[0]
    body=json.dumps(dict(id='fake',model='gpt-6-luna',choices=[dict(finish_reason='stop',message=dict(content='B',refusal=None))],usage=dict(prompt_tokens=100,completion_tokens=1,prompt_tokens_details=dict(cached_tokens=0),completion_tokens_details=dict(reasoning_tokens=0))))
    calls=[]
    def create(**kwargs):calls.append(kwargs);return SimpleNamespace(text=body,headers={'x-request-id':'fake'},status_code=200)
    api=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(with_raw_response=SimpleNamespace(create=create))))
    j=Journal(tmp_path/'jobs.sqlite',cap=1)
    first=m.dispatch(c,job,j,a,api=api);second=m.dispatch(c,job,j,a,api=api)
    assert first==second and len(calls)==1 and first['raw_response_body']==body
    assert first['parsed']=='B' and first['cost_usd']==pytest.approx(.0000105)
