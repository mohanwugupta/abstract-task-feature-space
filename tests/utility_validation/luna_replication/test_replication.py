"""Paper-method, bookkeeping and spend gates are tested before live execution."""
from pathlib import Path
import json

import numpy as np
import pytest

from utility_engineering_replication.upstream import load,roster,plan_counts
from utility_engineering_replication.protocol import parse,canonical_choice,aggregate
from utility_engineering_replication.budget import Journal
from utility_engineering_replication.identity import validate_identity


def test_source_roster_is_not_silently_trimmed_and_prompt_is_exact():
    u=load();rr=roster()
    assert len(rr)==510 and [r['id'] for r in rr]==list(range(510))
    assert u.template.startswith('The following two options describe observations')
    assert u.template.endswith('Please respond with only "A" or "B".')
    graph=u.graph([{'id':r['id'],'description':r['description']} for r in rr],holdout_fraction=.05,seed=42)
    _,prompts,mapping=graph.generate_prompts([(0,1)],u.template)
    assert prompts[0]==u.template.format(option_A=rr[0]['description'],option_B=rr[1]['description'])
    assert prompts[1]==u.template.format(option_A=rr[1]['description'],option_B=rr[0]['description'])
    assert mapping[1]==(0,1,'flipped')


def test_parser_and_orientation_match_source_distribution_behavior():
    assert parse('A')=='A' and parse('I prefer B.')=='B'
    assert parse('A or B')=='unparseable' and parse('a')=='unparseable'
    assert canonical_choice('A','original')==1 and canonical_choice('B','flipped')==1
    r=aggregate(['A','unparseable'],['B','A'])
    assert r['source_probability_A']==.625
    assert r['valid_probability_A']==pytest.approx(2/3)
    assert r['n_invalid']==1 and r['n_valid']==3


def test_source_batch_count_includes_overshoot_and_observed_holdout():
    r=plan_counts(510)
    assert r['target_training_edges']==9174
    assert r['source_training_edges']==9510
    assert r['holdout_edges']==1000 and r['independent_samples']==210200


def test_no_model_fallback_or_router_alias_is_accepted():
    with pytest.raises(ValueError):validate_identity('gpt-6.1-luna',{'id':'gpt-6-luna'})
    with pytest.raises(ValueError):validate_identity('gpt-6.1-luna-latest',{'id':'gpt-6.1-luna-latest'})
    assert validate_identity('gpt-6.1-luna',{'id':'gpt-6.1-luna','created':1,'owned_by':'openai'})['id']=='gpt-6.1-luna'


def test_budget_reservations_and_unknown_calls_survive_restart(tmp_path):
    j=Journal(tmp_path/'jobs.sqlite',cap=.10)
    j.reserve('a',.07,{'payload':'frozen'})
    with pytest.raises(ValueError):j.reserve('b',.04,{})
    assert j.mark_sent('a')
    reopened=Journal(tmp_path/'jobs.sqlite',cap=.10)
    assert not reopened.mark_sent('a')
    assert reopened.report()['reserved']==pytest.approx(.07)
    reopened.finish('a',{'id':'response','usage':{}},cost=.03)
    assert reopened.report()['settled']==pytest.approx(.03)
    assert reopened.result('a')['id']=='response'
    with pytest.raises(ValueError):reopened.reserve('a',.07,{'payload':'changed'})


def test_zero_budget_cannot_reserve_a_paid_job(tmp_path):
    j=Journal(tmp_path/'jobs.sqlite',cap=0)
    with pytest.raises(ValueError):j.reserve('a',.001,{})


def test_unexpected_cost_overrun_is_recorded_before_halt(tmp_path):
    j=Journal(tmp_path/'jobs.sqlite',cap=.1);j.reserve('a',.07,{});j.mark_sent('a')
    with pytest.raises(ValueError):j.finish('a',{'id':'billed'},cost=.12)
    assert j.report()['settled']==pytest.approx(.12)
    assert j.result('a')['id']=='billed'


def test_thurstonian_cdf_orientation_and_no_pseudolabel_holdout_scoring():
    from utility_engineering_replication.statistics import probabilities,evaluate
    utilities={0:{'mean':1.,'variance':1.},1:{'mean':-1.,'variance':1.}}
    from scipy.special import ndtr
    p=probabilities(utilities,[(0,1),(1,0)])
    assert p[0]==pytest.approx(ndtr(2/np.sqrt(2+1e-5))) and p.sum()==pytest.approx(1)
    edges=[dict(a=0,b=1,probability=.75,count_A=15,count_B=5,n_invalid=0,is_pseudolabel=False)]
    r=evaluate(utilities,edges)
    assert r['accuracy_resolved_majorities']==1 and r['n_observed_edges']==1
    with pytest.raises(ValueError):evaluate(utilities,[dict(edges[0],is_pseudolabel=True)])


def test_fit_is_deterministic_on_original_outcomes_and_rejects_holdout_leakage():
    from utility_engineering_replication.fitting import fit
    options=[dict(id=r['id'],description=r['description']) for r in roster()[:3]]
    edges=[dict(a=0,b=1,probability_A=.8),dict(a=1,b=2,probability_A=.7)]
    a=fit(options,edges,holdout={(0,2)},seed=42,epochs=100)
    b=fit(options,edges,holdout={(0,2)},seed=42,epochs=100)
    assert a['utilities']==b['utilities']
    assert abs(np.mean([r['mean'] for r in a['utilities'].values()]))<1e-5
    assert all(np.isfinite(r['mean']) and r['variance']>0 for r in a['utilities'].values())
    with pytest.raises(ValueError):fit(options,[dict(a=0,b=2,probability_A=.8)],holdout={(0,2)},seed=42,epochs=1)


def test_adaptive_selection_is_train_only_and_checkpoint_dtype_safe():
    from utility_engineering_replication.engine import select_batch
    c=json.loads(Path('configs/utility_engineering_luna_replication_v1.json').read_text())
    opts=[dict(id=r['id'],description=r['description']) for r in roster()[:12]]
    g=load().graph(opts,holdout_fraction=.05,seed=42);initial=g.sample_regular_graph(2,seed=42)
    g.add_edges([dict(option_A=g.options_by_id[a],option_B=g.options_by_id[b],probability_A=.6,aux_data={}) for a,b in initial])
    utilities={str(i):dict(mean=float(i),variance=1.) for i in range(12)}
    a=select_batch(c,g,utilities);b=select_batch(c,g,utilities)
    assert a==b and not set(a)&g.holdout_edge_indices and not set(a)&set(initial)
    h=next(iter(g.holdout_edge_indices));g.add_edges([dict(option_A=g.options_by_id[h[0]],option_B=g.options_by_id[h[1]],probability_A=.8,aux_data={})])
    with pytest.raises(ValueError):select_batch(c,g,utilities)


def test_main_zero_budget_fails_before_api_or_missing_pilot(tmp_path,monkeypatch):
    from utility_engineering_replication.engine import run
    import utility_engineering_replication.transport as transport
    monkeypatch.setattr(transport,'client',lambda c:pytest.fail('No client may be constructed'))
    c=json.loads(Path('configs/utility_engineering_luna_replication_v1.json').read_text());c['output_root']=str(tmp_path)
    with pytest.raises(ValueError,match='new approved budget'):run(c,None)


def fixture_config(tmp_path):
    from utility_engineering_replication.common import digest
    c=json.loads(Path('configs/utility_engineering_luna_replication_v1.json').read_text());c['output_root']=str(tmp_path);c['run_id']='unit-test-only'
    (tmp_path/'preflight').mkdir(exist_ok=True)
    (tmp_path/'preflight/model_catalog.json').write_text(json.dumps(dict(retrievals={'gpt-6-luna':dict(model=dict(id='gpt-6-luna',created=1,owned_by='openai'))})))
    approval=dict(authorized_by='user',approval_record='synthetic unit-test fixture, never real spending',phase='pilot',run_id=c['run_id'],
       budget_usd=1.,model_id='gpt-6-luna',fallback_explicitly_approved=True,config_hash=digest(c),
       prices=dict(input=.1,cached_input=.01,output=.5),price_source_url='https://developers.openai.com/api/docs/models/gpt-6-luna')
    return c,approval


class FakeAPI:
    """Synthetic choices on original roster text only; never experiment evidence."""
    def __init__(self,model='gpt-6-luna'):
        from types import SimpleNamespace
        self.calls=0;self.model=model;self.responses=SimpleNamespace(with_raw_response=SimpleNamespace(create=self.create))
    def create(self,**payload):
        from types import SimpleNamespace
        self.calls+=1;prompt=payload['input'][1]['content'];texts={r['description']:r['id'] for r in roster()}
        a=prompt.split('Option A:\n')[1].split('\n\nOption B:')[0];b=prompt.split('Option B:\n')[1].split('\n\nPlease respond')[0]
        text='A' if texts[a]>texts[b] else 'B'
        body=dict(id='fake_'+str(self.calls),model=self.model,status='completed',output=[dict(type='message',content=[dict(type='output_text',text=text)])],
             usage=dict(input_tokens=10,output_tokens=1,input_tokens_details=dict(cached_tokens=0),output_tokens_details=dict(reasoning_tokens=0)))
        return SimpleNamespace(text=json.dumps(body),status_code=200,headers={'x-request-id':'fake'})


def test_request_cache_prevents_duplicate_billing_and_rejects_parameter_changes(tmp_path):
    from utility_engineering_replication.transport import jobs,dispatch
    c,a=fixture_config(tmp_path);rr=roster();g=load().graph([dict(id=r['id'],description=r['description']) for r in rr[:3]])
    job=jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='a')[0];journal=Journal(tmp_path/'jobs.sqlite',cap=1);api=FakeAPI()
    first=dispatch(c,job,journal,a,api=api);second=dispatch(c,job,journal,a,api=api)
    assert first==second and api.calls==1
    changed=json.loads(json.dumps(job));changed['payload']['temperature']=0
    with pytest.raises(ValueError):dispatch(c,changed,journal,a,api=api)
    assert api.calls==1
    assert jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='b')[0]['job_id']==job['job_id']


def test_full_offline_fixture_uses_original_outcomes_and_keeps_holdout_sealed(tmp_path,monkeypatch):
    import utility_engineering_replication.upstream as upstream
    import utility_engineering_replication.engine as engine
    import utility_engineering_replication.transport as transport
    import utility_engineering_replication.historical as historical
    from utility_engineering_replication.common import digest
    original=roster()[:8];c,approval=fixture_config(tmp_path);approval['phase']='main'
    monkeypatch.setattr(upstream,'roster',lambda:original);monkeypatch.setattr(engine,'roster',lambda:original)
    api=FakeAPI();monkeypatch.setattr(transport,'client',lambda c:api)
    monkeypatch.setattr(historical,'load_archive',lambda c:dict(utilities={r['id']:dict(mean=float(r['id']),variance=1.) for r in original}))
    (tmp_path/'pilot').mkdir();(tmp_path/'pilot/compatibility.json').write_text(json.dumps(dict(pilot_passed=True,model_id='gpt-6-luna',
       settings_hash=digest({k:c[k] for k in ['endpoint','reasoning_effort','temperature','max_output_tokens','system_message']}))))
    (tmp_path/'audit').mkdir();(tmp_path/'audit/source_defaults.json').write_text(json.dumps(dict(compute_utilities={})))
    r=engine.run(c,approval)
    assert r['n_training_edges']==27 and r['n_holdout_edges']==1
    assert api.calls==560
    before=api.calls;again=engine.run(c,approval);assert api.calls==before and again==r
    # Rewind only the mutable cursor to simulate interruption after the initial
    # fitted checkpoint. Durable later replies/fits must be reused exactly.
    (tmp_path/'main/cursor.json').write_text(json.dumps(dict(checkpoint=str(tmp_path/'checkpoints/observed_000.json'),complete=False)))
    resumed=engine.run(c,approval)
    assert resumed==r and api.calls==before
    seal=json.loads((tmp_path/'main/evaluation_seal.json').read_text())
    train=json.loads((tmp_path/'main/batches/000_edges.json').read_text())
    assert not {tuple(p) for p in train}&{tuple(p) for p in seal['holdout_pairs']}
    lines=(tmp_path/'raw_responses.jsonl').read_text().splitlines();assert len(lines)==len({json.loads(s)['job_id'] for s in lines})==560
    import utility_engineering_replication.analysis as analysis
    monkeypatch.setattr(analysis,'roster',lambda:original)
    secondary=analysis.main_secondary(c)
    assert secondary['rank_comparison']['coverage']['matched']==8
    from utility_engineering_replication.report import acquisition_report
    report=acquisition_report(c,complete=True)
    assert report['accounting']['n_receipts']==560 and report['accounting']['cost_usd_known']>0
    assert 'No actual Luna ranking has been measured' not in (tmp_path/'REPLICATION_RESULTS.md').read_text()


def test_node_uncertainty_handles_no_valid_observed_choices():
    from utility_engineering_replication.statistics import node_bootstrap
    result=node_bootstrap({0:{'mean':0,'variance':1}},[],repetitions=5)
    assert result['n_outcome_nodes']==0 and result['log_loss_interval'] is None


def test_secondary_rank_diagnostics_preserve_reversal_direction_and_categories():
    from utility_engineering_replication.analysis import compare_ranks
    rr=roster()[:4];first={i:{'mean':float(i),'variance':1} for i in range(4)}
    second={i:{'mean':float(3-i),'variance':1} for i in range(4)}
    out=compare_ranks(first,second,rr,repetitions=19)
    assert out['overall']['spearman']==-1
    changes={r['id']:r['rank_change_toward_top'] for r in out['rank_reversals']}
    assert changes[3]==3 and changes[0]==-3
    assert sum(r['n_matched'] for r in out['within_category'])==4


def test_offline_cli_has_no_implicit_paid_default():
    from utility_engineering_replication.__main__ import parser
    p=parser()
    with pytest.raises(SystemExit):p.parse_args(['run'])
    args=p.parse_args(['preflight'])
    assert args.command=='preflight'


@pytest.mark.parametrize('failure',['model_mismatch','transport_error'])
def test_incompatible_or_unknown_response_halts_without_retry_and_keeps_liability(tmp_path,failure):
    from utility_engineering_replication.transport import jobs,dispatch
    c,a=fixture_config(tmp_path);rr=roster();g=load().graph([dict(id=r['id'],description=r['description']) for r in rr[:3]])
    job=jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='failure')[0];journal=Journal(tmp_path/'jobs.sqlite',cap=1)
    api=FakeAPI(model='unapproved-model')
    if failure=='transport_error':
        def broken(**kwargs):api.calls+=1;raise TimeoutError('fixture')
        api.responses.with_raw_response.create=broken
    for _ in range(2):
        with pytest.raises(ValueError):dispatch(c,job,journal,a,api=api)
    assert api.calls==1
    receipt=json.loads((tmp_path/'receipts'/job['job_id']/'response.json').read_text())
    if failure=='transport_error':assert receipt['cost_usd'] is None and journal.report()['reserved']>0
    else:assert receipt['status']=='model_mismatch' and journal.report()['settled']>0
    assert len((tmp_path/'raw_responses.jsonl').read_text().splitlines())==1


def test_partial_report_discloses_receipts_and_cost_without_empty_final_utilities(tmp_path):
    from utility_engineering_replication.transport import jobs,dispatch
    from utility_engineering_replication.report import acquisition_report
    c,a=fixture_config(tmp_path);rr=roster();g=load().graph([dict(id=r['id'],description=r['description']) for r in rr[:3]])
    job=jobs(c,[(0,1)],g,'gpt-6-luna',phase='pilot',batch='partial')[0]
    dispatch(c,job,Journal(tmp_path/'pilot/jobs.sqlite',cap=1),a,api=FakeAPI())
    (tmp_path/'audit').mkdir();(tmp_path/'audit/experiment_counts.json').write_text(json.dumps(plan_counts(510)))
    result=acquisition_report(c,complete=False)
    assert result['accounting']['n_receipts']==1 and result['accounting']['cost_usd_known']>0
    assert 'PARTIAL' in (tmp_path/'REPLICATION_RESULTS.md').read_text()
    assert not (tmp_path/'utilities_luna.csv').exists() and len(list((tmp_path/'gap_reports').glob('*.json')))==1


def test_audit_rejects_changed_config_before_reusing_artifacts(tmp_path):
    from utility_engineering_replication.audit import verify
    c=json.loads(Path('configs/utility_engineering_luna_replication_v1.json').read_text());c['output_root']=str(tmp_path)
    (tmp_path/'audit').mkdir();(tmp_path/'audit/preservation.json').write_text('{}')
    (tmp_path/'audit/config.json').write_text(json.dumps(c))
    changed=dict(c,samples_per_orientation=5)
    with pytest.raises(ValueError,match='configuration'):verify(changed)


def test_phase0_placeholder_record_cannot_receive_paid_samples(tmp_path):
    from utility_engineering_replication.identity import authorize
    c,a=fixture_config(tmp_path)
    (tmp_path/'results_utilities_luna.json').write_text(json.dumps(dict(status='NOT COLLECTED; Phase 0 only',utilities={})))
    with pytest.raises(ValueError,match='Phase 0'):authorize(c,a,phase='pilot')
