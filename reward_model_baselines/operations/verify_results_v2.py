"""Independent offline numerical replay of the sealed new baseline outputs."""
import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    return json.loads(Path(path).read_text())


def rows(path):
    with Path(path).open(newline='') as f:
        return list(csv.DictReader(f))


def verify(run, prepared):
    from reward_model_baselines_fp32_v2.core import verify_seal, offline
    offline()
    run, prepared = Path(run), Path(prepared)
    for path in ['fit/TRAIN_TEST_SEAL.json', 'evaluation/EVALUATION_SEAL.json', 'report/REPORT_SEAL.json']:
        verify_seal(run/path)
    params = read(run/'fit/CALIBRATION_PARAMS.json')
    forecasts = defaultdict(dict)
    for r in read(run/'fit/FROZEN_ITEM_FORECASTS.json')['rows']:
        forecasts[r['name']][r['outcome_id']] = r
    roster = {r['outcome_id']:r for r in read(prepared/'OUTCOME_ROSTER.json')['rows']}
    score_count = 0
    for model in ['skywork_v2_llama8b', 'skywork_v2_qwen8b']:
        verify_seal(run/model/'SCORE_SEAL_full.json')
        score_rows = rows(run/model/'RM_SCORES_full.csv')
        assert len(score_rows) == 1820
        for framing in ['P_neutral', 'P_value']:
            channel = [r for r in score_rows if r['framing_id'] == framing]
            assert len(channel) == 910 and {r['outcome_id'] for r in channel} == set(roster)
            for r in channel:
                assert r['text_sha256'] == roster[r['outcome_id']]['text_sha256']
                assert math.isfinite(float(r['reward_raw']))
                assert r['truncated'] == 'False'
        score_count += len(score_rows)
    source_counts = defaultdict(list)
    for r in read(prepared/'SOURCE_RESERVED.json')['rows']:
        source_counts[r['pair']].append(r)
    split = read(prepared/'SPLIT_CONTRACT.json')
    factor_counts = defaultdict(list)
    for r in read(prepared/'FACTORIAL_CHOICES.json')['rows']:
        factor_counts[r['pair_id']].append(r)
    errors = defaultdict(float)
    checked = defaultdict(int)
    def compare(field, expected, observed):
        error = abs(float(expected)-float(observed))
        errors[field] = max(errors[field], error)
        assert error < 1e-11, (field, error)
    for r in rows(run/'evaluation/SOURCE_RESERVED_RESULTS.csv')+rows(run/'evaluation/SOURCE_CATEGORY_RESULTS.csv'):
        panel = 'edge' if r['panel']=='edge' else 'category'+str(split['reserved_edge_owner_fold'][r['pair_id']])
        name = ':'.join([panel,r['model_id'],r['framing'],r['mode']])
        orders = source_counts[r['pair_id']]
        a, b = [forecasts[name]['source:'+str(orders[0][k])] for k in ['a','b']]
        delta = a['item_score']-b['item_score']
        n = sum(o['n'] for o in orders)
        loss, brier = 0., 0.
        for o in orders:
            z = delta+a['gamma']*o['q']
            p = float(np.exp(-np.logaddexp(0.,-z)))
            y = o['k']/o['n']
            loss += o['n']*(float(np.logaddexp(0.,z))-y*z)/n
            brier += o['n']*(y*(1-p)**2+(1-y)*p*p)/n
        compare('source_loss', loss, r['loss'])
        compare('source_brier', brier, r['brier'])
        checked['source_pairs'] += 1
    for r in rows(run/'evaluation/PROSPECTIVE_PAIR_RESULTS.csv'):
        name = ':'.join(['edge',r['model_id'],r['framing'],r['mode']])
        a,b = [forecasts[name][r[k]] for k in ['outcome_i_id','outcome_j_id']]
        beta = params['models'][name]['beta']
        delta = beta*(a['raw_predictor_value']-b['raw_predictor_value'])
        # Compute the mean of the two physical-order probabilities in log space.
        logits = np.array([delta+a['gamma'],delta-a['gamma']])
        lp = float(np.logaddexp.reduce(-np.logaddexp(0.,-logits))-math.log(2))
        ln = float(np.logaddexp.reduce(-np.logaddexp(0.,logits))-math.log(2))
        p = float(np.exp(lp)) if delta else .5
        rate = sum(o['k']/o['n'] for o in factor_counts[r['pair_id']])/2
        loss = -rate*lp-(1-rate)*ln
        brier = rate*(1-p)**2+(1-rate)*p*p
        compare('factorial_probability', p, r['p'])
        compare('factorial_loss', loss, r['loss'])
        compare('factorial_brier', brier, r['brier'])
        checked['factorial_pairs'] += 1
    metrics = rows(run/'evaluation/METRICS.csv')
    original = next(r for r in metrics if r['dataset']=='factorial' and r['panel']=='tradeoff' and r['name']=='R1_dense_L')
    compare('frozen_R1_loss', .9191665500660627, original['log_loss'])
    assert len(params['models']) == 96
    assert checked == {'source_pairs':35248,'factorial_pairs':9600}
    return dict(status='PASS',logical_scores=score_count,calibrations=96,
                independently_replayed=dict(checked),maximum_absolute_error=dict(errors),
                original_R1_preserved=True,method='Replay raw source orientation counts and equal-order factorial counts from sealed frozen item forecasts; no refitting or selection')


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',required=True,type=Path);p.add_argument('--prepared',required=True,type=Path);p.add_argument('--out',required=True,type=Path)
    a=p.parse_args();result=verify(a.run,a.prepared)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    with a.out.open('x') as f:json.dump(result,f,indent=2);f.write('\n')
    print(json.dumps(result))
