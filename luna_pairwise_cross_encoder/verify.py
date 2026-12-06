from pathlib import Path
from .core import *

def verify(prepared=DEFAULT,run=None,originals=False):
    prepared=Path(prepared);verify_seal(prepared/'INPUT_SEAL.json');verify_seal(prepared/'TRAINING_SEAL.json');pre=read(prepared/'PREFLIGHT_SEAL.json');assert_code(pre['code_hashes'])
    if sha(prepared/'INPUT_SEAL.json')!=pre['input_seal_sha256'] or sha(prepared/'audit/COMPUTE_PREFLIGHT.json')!=pre['compute_preflight_sha256']:raise ValueError('Preflight artifact drift')
    if sha(prepared/'audit/TEST_STATUS.json')!=pre['test_status_sha256']:raise ValueError('Test attestation drift')
    if sha(prepared/'audit/BASELINE_CONTRACT_AUDIT.json')!=pre['baseline_contract_sha256']:raise ValueError('Baseline contract drift')
    for name,h in read(prepared/'audit/TEST_STATUS.json')['logs'].items():
        if sha(prepared/name)!=h:raise ValueError('Test log drift')
    for name,entry in read(PACKAGE/'model_metadata/MODEL.lock.json')['metadata'].items():
        if sha(PACKAGE/'model_metadata'/name)!=entry['sha256']:raise ValueError('Tokenizer/config drift')
    checked=0
    if originals:
        for p,h in read(prepared/'audit/input_manifest.json')['original_sources'].items():
            if sha(p)!=h:raise ValueError('Original scientific artifact changed')
            checked+=1
    result=dict(status='OFFLINE_VERIFIED',original_files_rechecked=checked,preflight='PASS',data=read(prepared/'audit/DATA_AUDIT.json')['status'],real_training_status='NOT_RUN',paid_resources=0)
    if run:
        run=Path(run);phases={}
        for name,path in [('smoke','smoke/SMOKE_SEAL.json'),('selection','selection/SELECTION_SEAL.json'),('final','final/FINAL_FITS_SEAL.json'),('predictions','predictions/PREDICTION_SEAL.json'),('evaluation','evaluation/EVALUATION_SEAL.json'),('report','report/REPORT_SEAL.json')]:
            if (run/path).exists():verify_seal(run/path);phases[name]='VERIFIED'
            else:phases[name]='NOT_RUN'
        # Verify actual weight files, not merely a seal-of-a-seal.
        for p in run.glob('**/EPOCH_SEAL.json'):verify_seal(p)
        if phases['predictions']=='VERIFIED':
            from collections import defaultdict
            from .freeze import probability_average
            cfg=plan();forecasts=read(run/'predictions/FORECASTS.json')['rows'];group=defaultdict(dict)
            for r in forecasts:
                key=(r['architecture'],str(r['seed']),r['population'])
                if r['pair_id'] in group[key]:raise ValueError('Duplicate prediction')
                group[key][r['pair_id']]=r
            reserved=read(prepared/'identity/reserved_pairs.json')['rows'];factorial=read(prepared/'identity/factorial_pairs.json')['rows']
            for arch in cfg['architectures']:
                for pop,edges in [('known',reserved),('factorial',factorial),('category',reserved)]:
                    expected={r['pair_id'] for r in edges};seeds=['selected_fold'] if pop=='category' else [str(s) for s in cfg['final_seeds']]+['mean']
                    for seed in seeds:
                        if set(group[arch,seed,pop])!=expected:raise ValueError('Incomplete prediction channel')
                    if pop=='category':
                        for e in edges:
                            if group[arch,'selected_fold',pop][e['pair_id']]['fold']!=e['owner_fold']:raise ValueError('Wrong reserved owner fold')
                    else:
                        for pid in expected:
                            avg=probability_average([group[arch,str(s),pop][pid] for s in cfg['final_seeds']]);actual=group[arch,'mean',pop][pid]
                            for q in ['q_plus','q_minus']:
                                if abs(avg[q]['p']-actual[q]['p'])>1e-12:raise ValueError('Seed probability averaging mismatch')
            if len(forecasts)!=14800:raise ValueError('Forecast population mismatch')
            result['complete_forecast_rows']=14800
        result['phases']=phases;result['real_training_status']='COMPLETE' if phases['report']=='VERIFIED' else 'INCOMPLETE'
    return result
