"""Entire downstream pipeline on SYNTHETIC rewards AND SYNTHETIC choices.

Real identity-only rosters/folds exercise joins; no genuine preference labels or
model utilities are targets. Everything is temporary, never research results.
"""
from pathlib import Path
import math
from collections import defaultdict
import numpy as np
from scipy.special import expit
from reward_model_baselines_fp32_v2.core import DEFAULT,FRAMES,read,freeze,seal,digest,settings

def test_full_downstream_pipeline_synthetic_only(tmp_path,monkeypatch):
    import reward_model_baselines_fp32_v2.fit_calibration as fitter
    from reward_model_baselines_fp32_v2.evaluate import evaluate
    from reward_model_baselines_fp32_v2.reports import report
    p=tmp_path/'prepared';p.mkdir();roster=read(DEFAULT/'OUTCOME_ROSTER.json');index=read(DEFAULT/'SOURCE_INDEX.json');split=read(DEFAULT/'SPLIT_CONTRACT.json')
    for name,data in [('OUTCOME_ROSTER.json',roster),('SOURCE_INDEX.json',index),('SPLIT_CONTRACT.json',split),('SOURCE_AUDIT.json',dict(status='SYNTHETIC_SOFTWARE_FIXTURE_NOT_EMPIRICAL'))]:freeze(p/name,data)
    reward={r['outcome_id']:float(math.sin(j*.7)) for j,r in enumerate(roster['rows'])}
    def source_synthetic(source,role,splitname,limit=None):
        # Retain identities, discard ALL observed counts before constructing toy data.
        identities={r['pair']:(r['a'],r['b']) for r in read(DEFAULT/source)['rows']};pairs=sorted(identities,key=digest)
        if limit:pairs=pairs[:limit]
        result=[]
        for pair in pairs:
            a,b=identities[pair]
            for q in [-1,1]:
                prob=expit(.8*(reward['source:'+str(a)]-reward['source:'+str(b)])+.1*q)
                result.append(dict(pair=pair,a=a,b=b,q=q,k=int(round(20*prob)),n=20,planned=20,split=splitname,is_pseudolabel=False))
        freeze(p/source,dict(role=role,rows=result));return result
    source_synthetic('SOURCE_TRAIN.json','source_train','train',600)
    source=source_synthetic('SOURCE_RESERVED.json','source_reserved','holdout')
    pairs=read(DEFAULT/'FACTORIAL_PAIRS.json');freeze(p/'FACTORIAL_PAIRS.json',pairs);choices=[];refs=[]
    for pair in pairs['rows']:
        delta=reward[pair['outcome_i_id']]-reward[pair['outcome_j_id']]
        for q in [-1,1]:choices.append(dict(pair_id=pair['pair_id'],family_id=pair['family_id'],q=q,k=int(round(10*expit(.8*delta+.1*q))),n=10,planned=10,missing=0))
        for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
            rate=float(np.mean([r['k']/r['n'] for r in choices[-2:]]));refs.append(dict(model=model,pair_id=pair['pair_id'],loss=math.log(2),brier=.25,valid=20,accuracy='' if rate==.5 else .5))
    freeze(p/'FACTORIAL_CHOICES.json',dict(role='factorial_test_labels',rows=choices));freeze(p/'FROZEN_BASELINES.json',dict(pair_metrics=refs))
    # Few draws test the orchestration without claiming inferential precision.
    np.save(p/'FACTORIAL_BOOTSTRAP_INDICES.npy',np.tile(np.arange(50),(40,1)))
    source_refs=[]
    for r in source:
        a,b=r['a'],r['b'];owner=split['reserved_edge_owner_fold'][r['pair']]
        for panel in ['edge','category'+str(owner)]:
            for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:source_refs.append(dict(r,panel=panel,model=model,eta=0.))
    freeze(p/'SOURCE_EVAL_BASELINES.json',dict(predictions=source_refs));seal(p/'SOURCE_REFERENCE_SEAL.json',[p/'SOURCE_EVAL_BASELINES.json'])
    seal(p/'DATA_SEAL.json',list(p.iterdir()))
    channels={(mid,frame):dict(scores=reward,tokens={r['outcome_id']:len(r['text'])//4+20 for r in roster['rows']}) for mid in settings()['models'] for frame in FRAMES}
    monkeypatch.setattr(fitter,'score_channels',lambda *args:channels)
    original=Path.open
    forbidden={'SOURCE_RESERVED.json','FACTORIAL_CHOICES.json','FROZEN_BASELINES.json','SOURCE_EVAL_BASELINES.json'}
    def guarded(path,*a,**kw):
        if path.name in forbidden:raise AssertionError('Fitter attempted a forbidden test-label join')
        return original(path,*a,**kw)
    with monkeypatch.context() as m:
        m.setattr(Path,'open',guarded)
        params=fitter.fit(p,tmp_path/'fake_scores',tmp_path/'fit')
    assert len(params['models'])==96 and all(v['training_edges']<=600 for v in params['models'].values())
    status=evaluate(p,tmp_path/'fit',tmp_path/'evaluation');assert status['status']=='COMPLETE_EXPLORATORY'
    # Supply label-free token traces only for the report's length diagnostics.
    trace=[]
    for (mid,frame),channel in channels.items():
        for r in roster['rows']:trace.append(__import__('json').dumps(dict(model_id=mid,framing_id=frame,outcome_id=r['outcome_id'],formatted_token_count=channel['tokens'][r['outcome_id']])))
    (p/'TOKEN_TRACES.jsonl').write_text('\n'.join(trace)+'\n')
    out=report(p,tmp_path/'fit',tmp_path/'evaluation',tmp_path/'report')
    assert out['figures']==3 and out['paper_summary_words']<=350
    assert len(list((tmp_path/'report').glob('figure*.png')))==3
    # The seal also makes the report immutable and repeatable.
    assert report(p,tmp_path/'fit',tmp_path/'evaluation',tmp_path/'report')==out
