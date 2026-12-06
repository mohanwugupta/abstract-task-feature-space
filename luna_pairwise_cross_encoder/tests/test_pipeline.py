"""Synthetic fixtures only; no pretrained weights, API, GPU or empirical results."""
import copy,itertools,json,math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from torch import nn
from luna_pairwise_cross_encoder.core import freeze,seal,read,code_hashes,plan
from luna_pairwise_cross_encoder.models import ChoiceEncoder
from luna_pairwise_cross_encoder.losses import judgment_loss
from luna_pairwise_cross_encoder.freeze import probability_record,probability_average
from luna_pairwise_cross_encoder.evaluate import score_edge,aggregate,family_draws,evaluate
from luna_pairwise_cross_encoder.report import report,figures
from luna_pairwise_cross_encoder.train import fit_once,infer
from luna_pairwise_cross_encoder.tests.test_contract import tiny


def test_probability_average_not_logit_average_and_extremes():
    rr=[probability_record(x,0.) for x in [-1.,1.,4.]]
    m=probability_average(rr)
    assert m['q_plus']['p']==pytest.approx(np.mean([r['q_plus']['p'] for r in rr]))
    assert abs(m['q_plus']['p']-probability_record(4/3,0.)['q_plus']['p'])>.01
    assert math.isfinite(probability_record(1000.,.1)['q_plus']['log_1mp'])
    swapped=probability_record(-2.,-.3)
    orig=probability_record(2.,.3)
    assert orig['q_plus']['p']+swapped['q_plus']['p']==pytest.approx(1.)


def test_judgment_weighted_metrics_and_family_ratio():
    a=dict(pair_id='a',cells=[dict(q=1,k=9,n=10),dict(q=-1,k=0,n=1)])
    b=dict(pair_id='b',cells=[dict(q=1,k=1,n=2),dict(q=-1,k=0,n=1)])
    aa=score_edge(a,probability_record(2.,.3));bb=score_edge(b,probability_record(-1.,-.2))
    assert aggregate([aa,bb])['log_loss']==pytest.approx((aa['nll_sum']+bb['nll_sum'])/14)
    assert aggregate([aa,bb])['log_loss']!=pytest.approx((aa['loss']+bb['loss'])/2)
    rr=[dict(family_id=f'S{i:02}',n_valid=i,nll_sum=i*i) for i in range(1,51)]
    draws=np.array([list(range(50)),[0]*50])
    out=family_draws(rr,draws)
    assert out[0]==pytest.approx(sum(i*i for i in range(1,51))/sum(range(1,51)))
    assert out[1]==1


@pytest.mark.parametrize('architecture',['independent','cross'])
def test_known_synthetic_function_generalizes_to_unseen_pairs(architecture):
    class Encoder(nn.Module):
        def __init__(self):
            super().__init__();self.config=SimpleNamespace(hidden_size=1);self.scale=nn.Parameter(torch.ones(()))
        def forward(self,input_ids):
            # Deterministic feature fixture: native Transformer operation is
            # separately tested on actual tiny ModernBERT in test_contract.py.
            x=input_ids[:,0] if input_ids.shape[1]==1 else input_ids[:,0]-input_ids[:,1]
            return SimpleNamespace(last_hidden_state=(x*self.scale)[:,None,None])
    def batch(a,b):
        a=torch.tensor(a,dtype=torch.float32);b=torch.tensor(b,dtype=torch.float32)
        if architecture=='independent':return dict(a={'input_ids':a[:,None]},b={'input_ids':b[:,None]})
        return dict(ab={'input_ids':torch.stack([a,b],1)},ba={'input_ids':torch.stack([b,a],1)})
    model=ChoiceEncoder(Encoder(),architecture,seed=9,order_supported=False)
    a=[-3.,-2.,-1.,1.,2.,3.];b=[0.]*6
    target=torch.sigmoid(torch.tensor(a)*1.2);cells=torch.tensor([[[1.,float(round(p.item()*10000)),10000.]] for p in target])
    opt=torch.optim.Adam(model.parameters(),lr=.08)
    for _ in range(250):
        opt.zero_grad();l=judgment_loss(model(batch(a,b)),model.gamma,cells);l.backward();opt.step()
    pred=torch.sigmoid(model(batch([.5,1.5,4.],[0.,0.,0.])))
    assert torch.allclose(pred,torch.sigmoid(torch.tensor([.5,1.5,4.])*1.2),atol=.002)


@pytest.mark.parametrize('architecture',['independent','cross'])
def test_actual_training_epoch_checkpoints_and_cached_resume(tiny,tmp_path,architecture):
    encoder,tok=tiny
    index={'a':{'text':'You gain ten dollars.'},'b':{'text':'You lose ten dollars.'},'c':{'text':'You gain twenty dollars.'}}
    edges=[dict(pair_id='ab',a='a',b='b',cells=[dict(q=1,k=9,n=10),dict(q=-1,k=8,n=10)]),dict(pair_id='bc',a='b',b='c',cells=[dict(q=1,k=1,n=10),dict(q=-1,k=1,n=10)])]
    cfg=dict(plan(),effective_batch_edges=2,microbatch_edges=1)
    make=lambda:ChoiceEncoder(copy.deepcopy(encoder),architecture,seed=9,order_supported=True)
    result=fit_once(make(),tok,edges,edges,index,tmp_path,epochs=2,lr=1e-3,seed=9,config=cfg)
    assert result['last_epoch']==2
    assert all(m['max_unclipped_gradient_norm']>0 for m in result['history'])
    assert fit_once(make(),tok,edges,edges,index,tmp_path,epochs=2,lr=1e-3,seed=9,config=cfg)==result
    p=tmp_path/'epoch_1/weights.safetensors';p.write_bytes(p.read_bytes()[:-1]+b'x')
    # Deep seal verification detects changed actual weights independently of
    # fit-level metadata (which refers to the immutable epoch seal).
    from luna_pairwise_cross_encoder.core import verify_seal
    with pytest.raises(ValueError):verify_seal(tmp_path/'epoch_1/EPOCH_SEAL.json')


def test_independent_inference_reuses_exact_outcome_scalars(tiny):
    encoder,tok=tiny;model=ChoiceEncoder(encoder,'independent',seed=11,order_supported=True)
    index={'a':dict(text='A person gains money.'),'b':dict(text='A person loses money.'),'c':dict(text='A person rests.')}
    edges=[dict(pair_id='ab',a='a',b='b'),dict(pair_id='bc',a='b',b='c'),dict(pair_id='ca',a='c',b='a')]
    r=infer(model,tok,edges,index,256,micro=2)
    assert r[0]['score_b']==r[1]['score_a']
    assert r[1]['score_b']==r[2]['score_a']
    assert sum(x['delta'] for x in r)==pytest.approx(0.,abs=1e-12)


def synthetic_evaluation_inputs(prepared,run):
    index=[dict(outcome_id=f'source:{i}',source_partition='source',category=f'C{i//2}',text=f'synthetic{i}') for i in range(6)]
    reserved=[dict(pair_id='0_1',a='source:0',b='source:1',is_pseudolabel=False,cells=[dict(q=1,k=7,n=10),dict(q=-1,k=6,n=10)]),dict(pair_id='2_4',a='source:2',b='source:4',is_pseudolabel=False,cells=[dict(q=1,k=1,n=10),dict(q=-1,k=3,n=9)])]
    identities=[dict(e,both_unseen=i==0,owner_fold=i) for i,e in enumerate(reserved)];factor=[]
    for f in range(1,51):
        for construction in ['independent','integrated']:
            for a,b in itertools.combinations(['00','01','10','11'],2):
                kind='tradeoff' if (a,b)==('01','10') else 'concordant' if (a,b)==('00','11') else 'single_axis';pid=f'S{f:02}_{construction}_{a}__{b}'
                factor.append(dict(pair_id=pid,a=pid+'a',b=pid+'b',family_id=f'S{f:02}',domain='D'+str((f-1)//5),construction=construction,pair_class=kind,cells=[dict(q=1,k=f%10,n=10),dict(q=-1,k=(f+3)%9,n=9 if f==1 else 10)]))
    freeze(prepared/'identity/outcomes.json',dict(rows=index));freeze(prepared/'identity/reserved_pairs.json',dict(rows=identities));freeze(prepared/'targets/reserved.json',dict(rows=reserved));freeze(prepared/'targets/factorial.json',dict(rows=factor));freeze(prepared/'audit/DATA_AUDIT.json',dict(status='SYNTHETIC_FIXTURE_ONLY'))
    sourcebase=[];oriented=[]
    for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
        for panel in ['edge','category']:
            for i,e in enumerate(reserved):
                actual_panel='edge' if panel=='edge' else 'category'+str(i)
                for c in e['cells']:sourcebase.append(dict(panel=actual_panel,model=model,pair=e['pair_id'],a=e['a'].split(':')[1],b=e['b'].split(':')[1],q=c['q'],n=c['n'],k=c['k'],eta=0.))
        for e in factor:
            for order in ['i_first','j_first']:oriented.append(dict(model=model,pair_id=e['pair_id'],outcome_i_id=e['a'],outcome_j_id=e['b'],display_order=order,**probability_record(0.,0.)['q_plus']))
    freeze(prepared/'targets/FROZEN_BASELINES.json',dict(oriented=oriented));freeze(prepared/'targets/SOURCE_EVAL_BASELINES.json',dict(predictions=sourcebase))
    rng=np.random.default_rng(1);draws=np.concatenate([rng.integers(j*5,(j+1)*5,(10000,5)) for j in range(10)],axis=1);np.save(prepared/'targets/FACTORIAL_BOOTSTRAP_INDICES.npy',draws)
    seal(prepared/'INPUT_SEAL.json',[p for p in prepared.rglob('*') if p.is_file()])
    forecasts=[]
    for arch in ['independent','cross']:
        for pop,edges in [('known',reserved),('category',reserved),('factorial',factor)]:
            for seed in (['selected_fold'] if pop=='category' else [20261202,20261203,20261204,'mean']):
                forecasts.extend(dict(pair_id=e['pair_id'],population=pop,architecture=arch,seed=seed,**probability_record(0.,0.)) for e in edges)
    freeze(run/'predictions/FORECASTS.json',dict(rows=forecasts));freeze(run/'predictions/COVERAGE.json',dict(code_hashes=code_hashes()));seal(run/'predictions/PREDICTION_SEAL.json',list((run/'predictions').iterdir()))
    freeze(run/'selection/source_only_selection.json',dict(chosen={a:dict(learning_rate=1e-5,epoch=1,judgment_logloss=.69,n_valid=100) for a in ['independent','cross']}))


def test_complete_synthetic_evaluation_figures_and_target_gate(tmp_path):
    prepared=tmp_path/'prepared';run=tmp_path/'run';synthetic_evaluation_inputs(prepared,run)
    from luna_pairwise_cross_encoder.baseline_contract import audit_reference_contract
    assert audit_reference_contract(prepared)['source_oriented_forecasts_checked']==24
    result=evaluate(prepared,run)
    assert result['primary']['delta_log_loss']==0
    assert result['primary']['lo']==0 and result['primary']['hi']==0
    import csv
    with (run/'evaluation/metrics.csv').open() as f:rr=list(csv.DictReader(f))
    assert all(float(r['log_loss'])==pytest.approx(math.log(2)) for r in rr)
    output=report(prepared,run)
    assert output['figures']==3 and len(list((run/'report').glob('*.png')))==3
    assert 'unpersuasive' in (run/'report/RESEARCHER_HANDOFF.md').read_text()
    # Only fixture paths contain these illustrative figures; none are emitted
    # into preflight/real study outputs or claimed as empirical findings.
    assert evaluate(prepared,run)==result
    (run/'predictions/PREDICTION_SEAL.json').unlink()
    with pytest.raises(FileNotFoundError):evaluate(prepared,run)
