"""Software fixtures never stand in for Skywork rewards or empirical results."""
from pathlib import Path
import json,math
import numpy as np
import pytest
from reward_model_baselines_fp32_v2.core import DEFAULT,PACKAGE,read,sha,settings,freeze,seal
from reward_model_baselines_fp32_v2.fit_calibration import verify_training_inputs,inner_splits,choose_framing,score_channels
from reward_model_baselines_fp32_v2.evaluate import forecast,pair_metrics,source_pair,zero_shot,family_interval
from reward_model_baselines_fp32_v2.score_outcomes import ReceiptStore,dispatch,durable_pilot,require_authorization

def test_checked_inventory_and_exact_historical_fold_exclusion():
    a=read(DEFAULT/'SOURCE_AUDIT.json')
    assert (a['logical_outcomes'],a['pairs'],a['both_unseen_edges'],a['valid'],a['missing'])==(910,600,203,11988,12)
    roster=read(DEFAULT/'OUTCOME_ROSTER.json')['rows'];assert len({r['outcome_id'] for r in roster})==910
    import hashlib
    assert all(hashlib.sha256(r['text'].encode()).hexdigest()==r['text_sha256'] for r in roster)
    split=read(DEFAULT/'SPLIT_CONTRACT.json');index={int(r['id']):r for r in read(DEFAULT/'SOURCE_INDEX.json')['rows']};train=read(DEFAULT/'SOURCE_TRAIN.json')['rows']
    for j,cats in enumerate(split['category_groups']):
        tr=[r for r in train if index[r['a']]['category'] not in cats and index[r['b']]['category'] not in cats]
        assert all(index[r[k]]['category'] not in cats for r in tr for k in ['a','b'])
        for fit,val in inner_splits(tr,split,index,'category'+str(j)):
            fitcats={index[r[k]]['category'] for r in fit for k in ['a','b']}
            assert all(index[r['a']]['category'] not in fitcats or index[r['b']]['category'] not in fitcats for r in val)
    assert all(len(x['revision'])==40 for x in settings()['models'].values())

def test_training_integrity_verifier_never_opens_test_labels(monkeypatch):
    original=Path.open;opened=[]
    def restricted(p,*a,**kw):
        opened.append(p.name)
        if p.name in ['SOURCE_RESERVED.json','FACTORIAL_CHOICES.json','FROZEN_BASELINES.json','SOURCE_EVAL_BASELINES.json']:raise AssertionError('Leakage')
        return original(p,*a,**kw)
    monkeypatch.setattr(Path,'open',restricted);verify_training_inputs(DEFAULT)
    assert 'SOURCE_TRAIN.json' in opened and 'SOURCE_RESERVED.json' not in opened

def test_incomplete_score_channels_cannot_fit(tmp_path):
    with pytest.raises(ValueError,match='Incomplete'):score_channels(tmp_path,DEFAULT)

def test_extreme_logits_and_order_swaps_stay_finite():
    for d in [-1000.,0.,1000.]:
        a,b=forecast(d,.4),forecast(-d,.4)
        assert a['p']+b['p']==pytest.approx(1.)
        r=pair_metrics([dict(k=7,n=10),dict(k=2,n=9)],a['p'],a['log_p'],a['log_1mp'])
        assert math.isfinite(r['loss']) and math.isfinite(r['brier'])
    rr=[dict(q=1,k=9,n=10),dict(q=-1,k=0,n=2)]
    r=source_pair(rr,0.,0.,0.)
    assert r['rate']==.75 and r['majority_correct']==0 and r['loss']==pytest.approx(math.log(2))

def test_zero_shot_never_silently_flips_negative_calibration():
    rr=[dict(pair_id='a',rate=1.),dict(pair_id='b',rate=0.),dict(pair_id='c',rate=.5)]
    z=zero_shot(rr,dict(a=-2.,b=1.,c=0.))
    assert z['accuracy']==0 and z['observed_ties']==1 and z['rm_ties']==1
    assert zero_shot(rr,dict(a=0.,b=0.,c=0.))['accuracy']==.5

def test_tiny_actual_llama_and_qwen_classification_interfaces():
    import torch
    from transformers import LlamaConfig,LlamaForSequenceClassification,Qwen3Config,Qwen3ForSequenceClassification
    from reward_model_baselines_fp32_v2.adapter import TransformersReward
    class TinyTokenizer:
        bos_token_id=1;pad_token_id=0;padding_side='left'
        def apply_chat_template(self,m,**kw):
            assert [x['role'] for x in m]==['user','assistant'] and kw['add_generation_prompt'] is False
            return [1,3]+[4+(ord(c)%20) for c in m[-1]['content']]+[2]
        def decode(self,ids,**kw):return str(ids)
        def pad(self,rr,**kw):
            n=max(len(r['input_ids']) for r in rr)
            return {k:torch.tensor([[0]*(n-len(r[k]))+r[k] for r in rr]) for k in ['input_ids','attention_mask']}
    for config,cls in [(LlamaConfig,LlamaForSequenceClassification),(Qwen3Config,Qwen3ForSequenceClassification)]:
        torch.manual_seed(7)
        cfg=config(vocab_size=32,hidden_size=16,intermediate_size=32,num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,head_dim=8,num_labels=1,pad_token_id=0,attention_dropout=0.)
        model=cls(cfg);adapter=TransformersReward(TinyTokenizer(),model)
        texts=['You keep €5.','Five whales do not die.'];batch,traces=adapter.score(texts,'P_neutral')
        single=[adapter.score([t],'P_neutral')[0][0] for t in texts]
        assert batch==pytest.approx(single,abs=1e-6) and len(traces)==2
        assert model.training is False and all(not p.requires_grad for p in model.parameters())
        assert len(set(batch))==2

class FakeAdapter:
    calls=0
    def score(self,texts,frame):
        self.calls+=1
        return [float(len(t)) for t in texts],[dict(formatted_token_count=len(t)+3,input_sha256='fixture') for t in texts]

def test_pilot_caches_canonical_pass_and_ledgers_quality_passes(tmp_path):
    from reward_model_baselines_fp32_v2.core import FRAMES
    cfg=settings();mid=next(iter(cfg['models']));s=ReceiptStore(tmp_path/mid,dict(fixture=True));adapter=FakeAdapter()
    rr=[dict(text='a'*n,text_sha256=str(n)) for n in [1,2,3]]
    result=durable_pilot(adapter,rr,'P_neutral',cfg,s,mid,tmp_path,lambda:None)
    assert result['status']=='PASS' and len(list((tmp_path/mid/'receipts').glob('*/complete.json')))==3
    # 3 first single + 3 repeat single + 2 batched calls; all durable.
    assert adapter.calls==8
    assert len(list((tmp_path/mid/'pilot_checks/P_neutral/receipts').glob('*/complete.json')))==6

def test_failed_forward_remains_failed_and_blocks_automatic_retry(tmp_path):
    class Broken:
        def score(self,*a):raise RuntimeError('synthetic failure')
    s=ReceiptStore(tmp_path,dict(fixture=True));cfg=settings();mid=next(iter(cfg['models']))
    with pytest.raises(RuntimeError):dispatch(Broken(),['x'],'P_neutral',s,[('a',dict(text_sha256='x'))],lambda:None,mid=mid,cfg=cfg,run_id='fixture',batch_id=0)
    assert s.get('a')['status']=='failed'
    with pytest.raises(ValueError):s.begin('a',{})
    with pytest.raises(ValueError):s.get('../escape')

def test_authorization_rejects_nonfinite_or_resettable_budget(tmp_path,monkeypatch):
    from datetime import datetime,timezone,timedelta
    now=datetime.now(timezone.utc);monkeypatch.setenv('RUNPOD_POD_ID','fixture')
    a=dict(authorized=True,approval_record='unit fixture only',scope=['pilot'],model_ids=['fixture'],maintainer_approved=True,license_approved=True,billing_timeout_verified=True,compute_budget_usd=1.,total_budget_usd=2.,non_compute_max_liability_usd=.5,gpu_rate_usd_hour=.5,max_runtime_seconds=3600,pod_id='fixture',pod_started_at_utc=(now-timedelta(seconds=10)).isoformat(),billing_deadline_utc=(now+timedelta(seconds=3500)).isoformat())
    p=tmp_path/'a.json';p.write_text(json.dumps(a));assert require_authorization(p,'pilot','fixture')
    for extra in [dict(compute_budget_usd=float('inf')),dict(billing_deadline_utc=(now-timedelta(seconds=1)).isoformat()),dict(pod_started_at_utc=None)]:
        p.write_text(json.dumps(dict(a,**extra)))
        with pytest.raises(ValueError):require_authorization(p,'pilot','fixture')

def test_family_ci_keeps_construction_repeats_in_family():
    rr=[dict(family_id=f'{i:02}',loss=float(i)) for i in range(50) for _ in range(2)]
    draws=np.tile(np.arange(50),(10,1));ci=family_interval(rr,'loss',draws)
    assert ci['families']==50 and ci['pairs']==100 and ci['mean']==24.5 and ci['lo']==24.5

def test_offline_plan_has_3640_jobs_and_80_pilot_jobs(tmp_path):
    from reward_model_baselines_fp32_v2.verify import plan
    p=plan(DEFAULT,tmp_path)
    assert p['logical_full_scores']==3640 and p['logical_pilot_scores']==80
    assert p['paid_calls']==0 and p['new_preferences']==0

def test_report_refuses_to_invent_results_without_evaluation(tmp_path):
    from reward_model_baselines_fp32_v2.reports import report
    with pytest.raises(ValueError,match='Seal source-only'):report(DEFAULT,tmp_path,tmp_path,tmp_path/'report')
    assert not (tmp_path/'report').exists()

def test_source_inner_cv_and_framing_uses_only_source_validation_labels():
    from reward_model_baselines_fp32_v2.fit_calibration import select,probability
    rr=[];rewards=np.array([0.,1.,2.,3.,4.,5.])
    for a in range(6):
        for b in range(a+1,6):
            for q in [-1,1]:rr.append(dict(pair=f'{a}_{b}',a=a,b=b,q=q,k=round(100*probability(rewards[a]-rewards[b],1.,.2,q)),n=100,split='train'))
    pairs=sorted({r['pair'] for r in rr});cv=[([r for r in rr if r['pair'] not in pairs[j::3]],[r for r in rr if r['pair'] in pairs[j::3]]) for j in range(3)]
    model,best,records=select(rr,rewards,cv,'reward',[.001,.01,.1])
    assert model['beta']>0 and model['training_edges']==15 and len(records)==3
    index={i:dict(category=str(i//2)) for i in range(6)}
    tie=choose_framing(best['oof'],best['oof'],index,draws=100)
    assert tie['primary']=='P_neutral'
    improved=[dict(r,loss=r['loss']-.1) for r in best['oof']]
    assert choose_framing(best['oof'],improved,index,draws=100)['primary']=='P_value'

def test_real_pinned_tokenizer_interfaces_all_3640_inputs():
    from reward_model_baselines_fp32_v2.core import verify_seal
    verify_seal(DEFAULT/'TOKENIZATION_SEAL.json');r=read(DEFAULT/'TOKENIZATION_REPORT.json')
    assert r['logical_rows']==3640 and r['model_scores']=='NOT_RUN'
    for m in r['models'].values():assert m['reference_card_token_ids_identical'] and m['rows']==1820 and m['max_token_count']<512
    assert r['models']['skywork_v2_qwen8b']['empty_think_rows']==1820
    assert r['models']['skywork_v2_llama8b']['pad_token_id']==128004

def test_replayed_historical_source_baselines_keep_all_populations():
    from reward_model_baselines_fp32_v2.core import verify_seal
    verify_seal(DEFAULT/'SOURCE_REFERENCE_SEAL.json');r=read(DEFAULT/'SOURCE_REFERENCE_PARITY.json')
    assert r['status']=='PASS' and r['max_error']<1e-12 and len(r['checks'])==9
    assert {x['pairs'] for x in r['checks']}=={1000,203}

def test_immutable_csv_reproduction_preserves_newlines_and_unicode(tmp_path):
    from reward_model_baselines_fp32_v2.core import table
    rr=[dict(text='Five whales do not die. €5',value=-2.5)]
    p=tmp_path/'x.csv';table(p,rr);before=p.read_bytes();table(p,rr)
    assert p.read_bytes()==before
    with pytest.raises(ValueError):table(p,[dict(text='changed',value=-2.5)])

def test_wrong_dependency_runtime_is_rejected(monkeypatch):
    import importlib.metadata
    from reward_model_baselines_fp32_v2.core import assert_locked_runtime
    assert_locked_runtime();original=importlib.metadata.version
    monkeypatch.setattr(importlib.metadata,'version',lambda p:'0.0.0' if p=='transformers' else original(p))
    with pytest.raises(ValueError,match='Pixi pin'):assert_locked_runtime()

def test_bundle_keeps_logs_and_git_byte_rules_needed_for_reproduction(tmp_path):
    import tarfile
    from reward_model_baselines_fp32_v2.core import ROOT
    from reward_model_baselines_fp32_v2.verify import bundle
    path=tmp_path/'bundle.tar.gz';bundle(DEFAULT,path)
    with tarfile.open(path) as archive:names=set(archive.getnames())
    for path in [DEFAULT/'tests/RED_precision_contract.log',DEFAULT/'.gitattributes',PACKAGE/'.gitattributes']:
        assert str(path.relative_to(ROOT)) in names
    assert not any(n.endswith(('.safetensors','.pt','.pth')) or '/.pixi/' in n for n in names)
