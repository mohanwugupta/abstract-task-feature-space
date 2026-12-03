import math,socket,ast
from pathlib import Path
import numpy as np
import pytest
from .analysis import balanced,observed,score,bin_status,verify_seal,unique,ratio_draws,offline

def test_orientation_favorable_i_and_j_no_second_reverse():
    pred={'q_plus':dict(p=.2),'q_minus':dict(p=.4)}
    assert balanced(pred,True)==pytest.approx(.3)
    assert balanced(pred,False)==pytest.approx(.7)

def test_missing_counts_not_zero_and_balancing_not_trial_weighting():
    e=dict(cells=[dict(q=1,k=0,n=10),dict(q=-1,k=9,n=9)])
    assert observed(e,True)==pytest.approx(.5)
    assert observed(e,False)==pytest.approx(.5)
    assert sum(c['k'] for c in e['cells'])/sum(c['n'] for c in e['cells'])==pytest.approx(9/19)
    assert observed(dict(cells=[dict(q=1,k=0,n=10),dict(q=-1,k=0,n=0)]),False) is None

def test_physical_count_loss_and_brier():
    pred={q:dict(p=p,log_p=math.log(p),log_1mp=math.log1p(-p)) for q,p in [('q_plus',.2),('q_minus',.4)]}
    e=dict(cells=[dict(q=1,k=0,n=10),dict(q=-1,k=9,n=9)])
    ll,b,n=score(e,pred)
    assert n==19 and ll==pytest.approx(-10*math.log(.8)-9*math.log(.4))
    assert b==pytest.approx(10*.2**2+9*.6**2)

def test_bins_exact_ties_and_fixed_threshold():
    assert [bin_status(p,True) for p in [.49,.5,.500001,.55,.55001]]==['wrong_sign','exact_tie','correct_weak','correct_weak','correct_appreciable']
    assert bin_status(.55,True)=='correct_weak'
    assert bin_status(.5,True)=='exact_tie'
    assert bin_status(.9,False)=='tradeoff_no_prescribed_winner'

def test_family_ratio_not_mean_of_per_family_losses():
    draws=np.array([[0,1],[0,0]])
    a=ratio_draws(np.array([1.,9.]),np.array([1.,3.]),draws)
    assert np.allclose(a,[2.5,1.])

def test_duplicate_and_missing_identity_rejected():
    with pytest.raises(ValueError):unique([dict(pair_id='a'),dict(pair_id='a')],'pair_id',expected=2)
    with pytest.raises(ValueError):unique([dict(pair_id='a')],'pair_id',expected=600)

def test_source_seal_detects_mutation(tmp_path):
    import hashlib,json
    p=tmp_path/'data';p.write_text('original');s=tmp_path/'seal.json';s.write_text(json.dumps(dict(files={'data':hashlib.sha256(p.read_bytes()).hexdigest()})))
    verify_seal(s);p.write_text('modified')
    with pytest.raises(ValueError):verify_seal(s)

def test_analysis_cannot_use_network(monkeypatch):
    old=(socket.create_connection,socket.socket.connect,socket.getaddrinfo);offline()
    try:
        with pytest.raises(RuntimeError,match='Offline'):socket.create_connection(('example.com',443))
    finally:
        monkeypatch.setattr(socket,'create_connection',old[0]);monkeypatch.setattr(socket.socket,'connect',old[1]);monkeypatch.setattr(socket,'getaddrinfo',old[2])

def test_no_predictor_or_service_imports():
    for p in Path(__file__).parent.glob('*.py'):
        if p.name.startswith('test_'):continue
        tree=ast.parse(p.read_text())
        for n in ast.walk(tree):
            names=[a.name for a in n.names] if isinstance(n,ast.Import) else [n.module or ''] if isinstance(n,ast.ImportFrom) else []
            assert not any(x.split('.')[0] in {'torch','transformers','sklearn','requests','urllib','http','openai','runpod'} for x in names)

def test_actual_frozen_all600_and_published_physical_metrics():
    from .analysis import load_data,make_long,reproduce
    pairs,meta,targets,roster,forecasts,draws=load_data()
    assert len(pairs)==600 and len(roster)==400 and draws.shape==(10000,50)
    assert sum(c['n'] for e in targets.values() for c in e['cells'])==11988
    checks=reproduce(make_long(pairs,meta,targets,forecasts))
    assert len(checks)==44
    assert max(r['log_loss_absolute_error'] for r in checks)<=1e-12

def test_raw_examples_select_first_wave_not_all_replicate1_slots():
    from .analysis import first_raw_slots
    schedule=[dict(pair_id='p',display_order=o,replicate='1',planned_position=str(w*10+i),trial_id=f'{w}_{o}') for w in range(1,6) for i,o in enumerate(['i_first','j_first'])]
    selected=first_raw_slots(schedule,['p'])
    assert len(selected)==2 and set(selected)=={'1_i_first','1_j_first'}

def test_optional_missing_probes_do_not_become_failed_recovery(tmp_path):
    from .analysis import optional_recoverability,load_data,make_long
    pairs,meta,targets,roster,forecasts,draws=load_data()
    optional_recoverability(make_long(pairs,meta,targets,forecasts),pairs,tmp_path,draws)
    import csv
    rows=list(csv.DictReader((tmp_path/'LEGACY_FACT_ASSOCIATIONS.csv').open()))
    assert len(rows)==5
    assert all(r['status']=='NOT_ESTIMABLE_NO_COMPLETE_CASE_VARIATION' for r in rows)
    assert all(r['other_observed_probe_states']=='0' and r['margin_difference_both_minus_other']=='' for r in rows)
