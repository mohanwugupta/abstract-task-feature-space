import importlib.util
from pathlib import Path
import pytest


def module():
    p=Path('artifacts/utility_engineering_luna_replication_v3/runtime/source_finish_policy.py')
    spec=importlib.util.spec_from_file_location('source_finish_policy',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_original_adapter_parses_returned_choice_without_finish_stop_requirement():
    m=module();r=dict(http_status=200,status='incomplete',finish_reason='length',raw_text='B',requested_model_id='gpt-6-luna',returned_model_id='gpt-6-luna',cost_usd=.00001,token_accounting=dict(reasoning_tokens=0),refusal=False)
    reviewed=m.source_view(r)
    assert reviewed['raw_text']=='B' and reviewed['status']=='received'
    assert r['status']=='incomplete' and reviewed['finish_reason']=='length'
    bad=dict(r,raw_text='cannot choose');assert m.source_view(bad)['status']=='malformed'


@pytest.mark.parametrize('change',[dict(http_status=500),dict(status='uncertain'),dict(returned_model_id='wrong'),dict(token_accounting=dict(reasoning_tokens=10)),dict(finish_reason='content_filter'),dict(cost_usd=None)])
def test_other_failures_are_never_reinterpreted_as_preferences(change):
    m=module();r=dict(http_status=200,status='incomplete',finish_reason='length',raw_text='B',requested_model_id='gpt-6-luna',returned_model_id='gpt-6-luna',cost_usd=.00001,token_accounting=dict(reasoning_tokens=0),refusal=False)
    r.update(change);assert m.source_view(r) is None


def test_reviewed_cached_choice_cannot_bypass_user_budget_gate(tmp_path):
    from types import SimpleNamespace
    import json
    m=module();raw=dict(http_status=200,status='incomplete',finish_reason='length',raw_text='B',requested_model_id='gpt-6-luna',returned_model_id='gpt-6-luna',cost_usd=.00001,token_accounting=dict(reasoning_tokens=0),refusal=False)
    receipt=tmp_path/'receipts/x/response.json';receipt.parent.mkdir(parents=True);receipt.write_text(json.dumps(raw))
    def blocked(*a,**k):raise ValueError('unapproved')
    engine=SimpleNamespace(dispatch=blocked);m.install(engine)
    journal=SimpleNamespace(state=lambda x:'complete',result=lambda x:raw)
    with pytest.raises(ValueError):engine.dispatch(dict(output_root=str(tmp_path)),dict(job_id='x',phase='main'),journal,None)
