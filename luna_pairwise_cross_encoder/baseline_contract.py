"""Validate exact archived reference schemas before any GPU spending."""
import math
from pathlib import Path
from .core import read

def audit_reference_contract(prepared):
    p=Path(prepared);factor=read(p/'targets/factorial.json')['rows'];reserved=read(p/'targets/reserved.json')['rows'];identities={r['pair_id']:r for r in read(p/'identity/reserved_pairs.json')['rows']}
    base=read(p/'targets/FROZEN_BASELINES.json')['oriented'];src=read(p/'targets/SOURCE_EVAL_BASELINES.json')['predictions'];by={(r['model'],r['pair_id'],r['display_order']):r for r in base};bs={(r['model'],r['panel'],r['pair'],int(r['q'])):r for r in src};nf=ns=0;error=0.
    if len(by)!=len(base) or len(bs)!=len(src):raise ValueError('Duplicate archived oriented forecasts')
    for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
        for e in factor:
            for order in ['i_first','j_first']:
                r=by[model,e['pair_id'],order]
                if r['outcome_i_id']!=e['a'] or r['outcome_j_id']!=e['b']:raise ValueError('Factorial reference endpoint swap')
                pp,lp,ln=[float(r[k]) for k in ['p','log_p','log_1mp']]
                if not all(math.isfinite(x) for x in [pp,lp,ln]) or not 0<=pp<=1:raise ValueError('Invalid archived forecast')
                error=max(error,abs(math.exp(lp)-pp),abs(math.exp(lp)+math.exp(ln)-1));nf+=1
        for e in reserved:
            for panel in ['edge','category'+str(identities[e['pair_id']]['owner_fold'])]:
                for c in e['cells']:
                    r=bs[model,panel,e['pair_id'],c['q']]
                    if 'source:'+str(r['a'])!=e['a'] or 'source:'+str(r['b'])!=e['b']:raise ValueError('Source reference endpoint mismatch')
                    if int(float(r['n']))!=c['n'] or int(float(r['k']))!=c['k'] or not math.isfinite(float(r['eta'])):raise ValueError('Source count/orientation mismatch')
                    ns+=1
    if error>1e-12:raise ValueError('Archived log probability inconsistency')
    return dict(status='PASS',factorial_oriented_forecasts_checked=nf,source_oriented_forecasts_checked=ns,max_probability_log_consistency_error=error,canonical_endpoint_and_count_joins='EXACT',category_panel_rule='category{frozen reserved owner_fold}; no literal category alias',new_model_scores_inspected=False)
