"""At-most-once local GPU forwards; no provisioning or checkpoint downloads."""
from pathlib import Path
import os,time,json,math
from datetime import datetime,timezone
from uuid import uuid4
from collections import Counter
import numpy as np
from .core import *

class ReceiptStore:
    def __init__(self,root,contract):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);freeze(self.root/'RUN_CONTRACT.json',contract)
    def get(self,key):
        if not key or '/' in key or '\\' in key or key in ['.','..']:raise ValueError('Invalid receipt identity')
        p=self.root/'receipts'/key
        if (p/'complete.json').exists():return read(p/'complete.json')
        if (p/'started.json').exists():return dict(status='uncertain',failure_reason='Forward was dispatched without a durable completion; do not silently reexecute')
        return None
    def begin(self,key,payload):
        if not key or '/' in key or '\\' in key or key in ['.','..']:raise ValueError('Invalid receipt identity')
        p=self.root/'receipts'/key;p.parent.mkdir(exist_ok=True)
        try:p.mkdir()
        except FileExistsError:raise ValueError('Receipt exists; no duplicate dispatch')
        freeze(p/'started.json',payload)
    def complete(self,key,payload):
        p=self.root/'receipts'/key
        if not (p/'started.json').exists():raise ValueError('Completion without dispatch')
        if payload.get('status')=='ok' and not math.isfinite(payload['reward_raw']):raise ValueError('Nonfinite reward')
        freeze(p/'complete.json',payload)

def channel_contract(cfg,mid,prepared):
    return dict(model=cfg['models'][mid],config_sha256=digest(cfg),roster_sha256=sha(Path(prepared)/'OUTCOME_ROSTER.json'),backend=cfg['backend'],dtype=cfg['dtype'],max_length=cfg['primary_max_length'],code={str(p.relative_to(PACKAGE)):sha(p) for p in codefiles()})

def cache_key(cfg,mid,frame,row):
    return digest([cfg['models'][mid]['revision'],cfg['models'][mid]['tokenizer_revision'],digest(FRAMES[frame]),row['text_sha256'],cfg['scientific_version'],cfg['dtype'],cfg['backend']])

def failure_coverage(store,cfg,mid,selected,scope):
    rr=[]
    for frame in FRAMES:
        for r in selected:
            entry=store.get(cache_key(cfg,mid,frame,r)) or dict(status='not_dispatched')
            rr.append(dict(entry,outcome_id=r['outcome_id'],framing_id=frame,source_partition=r['source_partition']))
    tag=uuid4().hex;table(store.root/('INCOMPLETE_'+scope+'_'+tag+'.csv'),rr)
    freeze(store.root/('INCOMPLETE_'+scope+'_'+tag+'.json'),dict(status='INCOMPLETE',expected=len(selected)*2,counts=dict(Counter(r['status'] for r in rr)),no_subset_evaluation=True))

def require_authorization(path,scope,mid):
    if path is None:raise ValueError('No live GPU authorization; preflight only')
    a=read(path)
    if a.get('authorized') is not True or not a.get('approval_record') or scope not in a.get('scope',[]) or mid not in a.get('model_ids',[]):raise ValueError('Explicit scoped user approval required')
    if not all(a.get(k) is True for k in ['maintainer_approved','license_approved','billing_timeout_verified']):raise ValueError('Maintainer/license/paid-runtime controls not approved')
    if not all(type(a.get(k)) in (float,int) and math.isfinite(a[k]) and a[k]>0 for k in ['compute_budget_usd','gpu_rate_usd_hour','max_runtime_seconds']):raise ValueError('Finite new budget/rate/runtime required')
    if a['gpu_rate_usd_hour']*a['max_runtime_seconds']/3600>a['compute_budget_usd']:raise ValueError('Maximum GPU liability exceeds approved new cap')
    if type(a.get('total_budget_usd')) not in (int,float) or not math.isfinite(a['total_budget_usd']) or a['total_budget_usd']<=0:raise ValueError('Explicit total budget including storage/disk required')
    extra=a.get('non_compute_max_liability_usd')
    if type(extra) not in (int,float) or not math.isfinite(extra) or extra<0 or a['compute_budget_usd']+extra>a['total_budget_usd']:raise ValueError('Compute plus non-compute liability exceeds total approval')
    if a.get('pod_id')!=os.environ.get('RUNPOD_POD_ID') or not a.get('pod_id'):raise ValueError('Authorization must bind this Pod; no credential values are logged')
    try:
        start=datetime.fromisoformat(a['pod_started_at_utc']);end=datetime.fromisoformat(a['billing_deadline_utc'])
        if start.utcoffset() is None or end.utcoffset() is None:raise ValueError()
        current=datetime.now(timezone.utc)
        if not start<=current<end or not 0<(end-start).total_seconds()<=a['max_runtime_seconds']:raise ValueError()
    except (KeyError,TypeError,ValueError):raise ValueError('A valid absolute Pod billing window is required; resume cannot reset it') from None
    return a

def deadline_guard(a):
    deadline=datetime.fromisoformat(a['billing_deadline_utc'])
    if datetime.now(timezone.utc)>=deadline:raise TimeoutError('Approved Pod billing window exhausted; independent autostop must stop billing')

def dispatch(adapter,texts,frame,store,jobs,guard,*,mid,cfg,run_id,batch_id):
    """Dispatch once; preserve every failed/uncertain attempt, including pilot checks."""
    guard()
    for key,row in jobs:store.begin(key,dict(model_id=mid,framing=frame,text_sha256=row['text_sha256'],dispatched_at=now()))
    try:
        values,traces=adapter.score(texts,frame)
        if len(values)!=len(jobs) or len(traces)!=len(jobs):raise ValueError('Scoring output row-count mismatch')
        payloads=[]
        for (key,row),value,trace in zip(jobs,values,traces):
            if not math.isfinite(value):raise ValueError('Nonfinite raw score')
            payloads.append((key,dict(status='ok',run_id=run_id,model_id=mid,hf_revision=cfg['models'][mid]['revision'],tokenizer_revision=cfg['models'][mid]['tokenizer_revision'],framing_id=frame,prompt_sha=digest(FRAMES[frame]),text_sha256=row['text_sha256'],reward_raw=float(value),formatted_token_count=trace['formatted_token_count'],max_length=cfg['primary_max_length'],truncated=False,backend='transformers_fp32_activations',dtype='bfloat16_weights_fp32_activations',raw_logit_dtype=trace.get('raw_logit_dtype','fixture_unrecorded'),logit_shape=[len(jobs),1],export_dtype='float32_to_python_float64',batch_id=batch_id,timestamp=now(),input_sha256=trace['input_sha256'])))
        for key,payload in payloads:store.complete(key,payload)
        return values,traces
    except Exception as exc:
        for key,row in jobs:
            if store.get(key).get('status')=='uncertain':store.complete(key,dict(status='failed',failure_reason=type(exc).__name__,model_id=mid,framing_id=frame,text_sha256=row['text_sha256']))
        raise RuntimeError('Scoring failed; receipts retained, no auto retry') from None

def durable_pilot(adapter,selected,frame,cfg,store,mid,run,guard):
    quality=ReceiptStore(Path(run)/mid/'pilot_checks'/frame,dict(parent_contract_sha=sha(Path(run)/mid/'RUN_CONTRACT.json'),frame=frame))
    rowbytext={r['text']:r for r in selected}
    class Logged:
        calls=0
        def score(self,texts,framing):
            baseline=self.calls<len(selected)
            jobs=[(cache_key(cfg,mid,frame,rowbytext[t]) if baseline else digest([self.calls,t]),rowbytext[t]) for t in texts]
            target=store if baseline else quality;self.calls+=1
            previous=[target.get(k) for k,r in jobs]
            if all(v and v.get('status')=='ok' for v in previous):
                return [v['reward_raw'] for v in previous],[dict(formatted_token_count=v['formatted_token_count'],input_sha256=v['input_sha256']) for v in previous]
            if any(previous):raise ValueError('Partial/failed pilot dispatch; explicit new registered attempt required')
            return dispatch(adapter,texts,framing,target,jobs,guard,mid=mid,cfg=cfg,run_id=Path(run).name,batch_id='pilot-'+str(self.calls))
    return pilot_checks(Logged(),[r['text'] for r in selected],frame,cfg)

def traced_adapter(adapter,prepared,mid):
    import hashlib
    expected={}
    for line in (Path(prepared)/'TOKEN_TRACES.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['model_id']==mid:expected[r['framing_id'],r['text_sha256']]=r
    class Checked:
        def score(self,texts,frame):
            values,traces=adapter.score(texts,frame)
            if len(values)!=len(texts) or len(traces)!=len(texts):raise ValueError('Scoring input/output count mismatch')
            for t,trace in zip(texts,traces):
                r=expected[frame,hashlib.sha256(t.encode()).hexdigest()]
                if trace['input_sha256']!=r['input_sha256'] or trace['formatted_token_count']!=r['formatted_token_count']:raise ValueError('GPU input differs from frozen preflight tokenization')
            return values,traces
    return Checked()

def verify_snapshot(spec,path):
    path=Path(path)
    import hashlib
    ident=next(k for k,v in settings()['models'].items() if v['repo_id']==spec['repo_id'])
    api=read(PACKAGE/'model_metadata'/ident/'hf_api.json')
    if api['sha']!=spec['revision']:raise ValueError('Wrong checkpoint index provenance')
    for item in api['siblings']:
        if item['rfilename'].endswith('.safetensors.index.json'):
            b=(path/item['rfilename']).read_bytes();blob=hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()
            if blob!=item['blobId']:raise ValueError('Pinned checkpoint weight-index mismatch')
    for name,meta in spec['metadata_files'].items():
        if name=='README.md' or name.startswith('LICENSE'):continue
        if not (path/name).is_file() or sha(path/name)!=meta['sha256']:raise ValueError('Pinned tokenizer/config mismatch: '+name)
    for meta in spec['weight_files']:
        name=meta['rfilename'];expected=meta.get('lfs',{}).get('sha256')
        if not expected or not (path/name).is_file() or sha(path/name)!=expected:raise ValueError('Reward checkpoint weight hash mismatch: '+name)
    if not spec['weight_files']:raise ValueError('No pinned reward-head weights in metadata')


def pilot_checks(adapter,texts,frame,cfg):
    # No labels: repeat, batch parity and spread are numerical interface checks.
    baseline=[]
    for t in texts:baseline+=adapter.score([t],frame)[0]
    repeated=[]
    for t in texts:repeated+=adapter.score([t],frame)[0]
    batched=[]
    for i in range(0,len(texts),cfg['batch_size']):batched+=adapter.score(texts[i:i+cfg['batch_size']],frame)[0]
    a,b,c=map(np.array,[baseline,repeated,batched]);ok=bool(np.isfinite([a,b,c]).all() and np.allclose(a,b,atol=cfg['repeat_atol'],rtol=cfg['repeat_rtol']) and np.allclose(a,c,atol=cfg['batch_atol'],rtol=cfg['batch_rtol']) and np.ptp(a)>cfg['minimum_pilot_range'])
    return dict(status='PASS' if ok else 'FAIL',max_repeat_abs=float(abs(a-b).max()),max_batch_abs=float(abs(a-c).max()),score_range=float(np.ptp(a)),repeat_atol=cfg['repeat_atol'],batch_atol=cfg['batch_atol'],batch_rtol=cfg['batch_rtol'],count=len(texts),actual_score_vectors=dict(single=baseline,repeated=repeated,batched=batched),no_preference_labels=True)


def score(prepared,run,mid,checkpoint,scope,authorization):
    prepared,run,checkpoint=map(Path,[prepared,run,checkpoint]);cfg=settings();a=require_authorization(authorization,scope,mid)
    if mid not in cfg['models'] or scope not in ['pilot','full']:raise ValueError('Unregistered model or stage')
    start=time.monotonic();guard=lambda:deadline_guard(a);guard()
    assert_locked_runtime()
    if checkpoint.resolve()!=Path(a['approved_model_paths'][mid]).resolve():raise ValueError('Checkpoint location lacks maintainer approval')
    if checkpoint.resolve()!=Path(cfg['models'][mid]['shared_path']).resolve() and not a.get('approved_local_staging',False):raise ValueError('Unapproved model staging path')
    verify_seal(prepared/'DATA_SEAL.json');verify_seal(prepared/'TOKENIZATION_SEAL.json');verify_snapshot(cfg['models'][mid],checkpoint)
    if scope=='full':
        for ident in cfg['models']:
            verify_seal(run/ident/'PILOT_SEAL.json')
            if read(run/ident/'PILOT_REPORT.json')['status']!='PASS':raise ValueError('Both-model GPU pilots must pass before full scoring')
            if read(run/ident/'PILOT_REPORT.json').get('pod_id')!=a['pod_id']:raise ValueError('A new Pod requires a new registered pilot/run; never silently mix hardware')
    roster=read(prepared/'OUTCOME_ROSTER.json')['rows'];pilot=read(prepared/'PILOT_ROSTER.json')['outcome_ids'];selected=[r for r in roster if scope=='full' or r['outcome_id'] in pilot]
    contract=channel_contract(cfg,mid,prepared);store=ReceiptStore(run/mid,contract)
    if (run/mid/('COVERAGE_'+scope+'.json')).exists():
        verify_seal(run/mid/('SCORE_SEAL_'+scope+'.json'))
        return dict(status='COMPLETE_CACHED_NO_GPU_LOAD',scope=scope,model_id=mid,rows=read(run/mid/('COVERAGE_'+scope+'.json'))['logical_rows'])
    if scope=='pilot' and (run/mid/'PILOT_STARTED.json').exists() and not (run/mid/'PILOT_REPORT.json').exists():raise ValueError('Interrupted pilot retained; explicit reviewed new run required')
    from .adapter import load_local
    # Checking the entire checkpoint is a bounded read, never a download.
    guard();adapter=traced_adapter(load_local(cfg['models'][mid],checkpoint,cfg['primary_max_length']),prepared,mid);import torch
    torch.cuda.reset_peak_memory_stats();runtime=metadata();launch=run/mid/'launches'/(uuid4().hex+'.json')
    freeze(launch,dict(runtime,started_at=now(),scope=scope,backend='transformers_fp32_activations',attention='eager',dtype='bfloat16_weights_fp32_activations',gpus=[torch.cuda.get_device_name(0)],authorization_sha256=sha(authorization),pod_started_at_utc=a['pod_started_at_utc'],billing_deadline_utc=a['billing_deadline_utc'],compute_budget_usd=a['compute_budget_usd'],max_runtime_seconds=a['max_runtime_seconds'],gpu_rate_usd_hour=a['gpu_rate_usd_hour']))
    if scope=='pilot':
        p=run/mid/'PILOT_REPORT.json'
        if not p.exists():
            started=run/mid/'PILOT_STARTED.json'
            if started.exists():raise ValueError('Interrupted pilot retained; explicit reviewed new run required')
            freeze(started,dict(started_at=now(),launch_sha=sha(launch)))
            try:checks={frame:durable_pilot(adapter,selected,frame,cfg,store,mid,run,guard) for frame in FRAMES}
            except Exception as exc:
                freeze(p,dict(status='FAIL',model_id=mid,failure_type=type(exc).__name__,message='Forward/timeout/receipt failure; see preserved attempt ledger. No automatic retry.',seconds=time.monotonic()-start,is_simulated=False))
                failure_coverage(store,cfg,mid,selected,scope)
                raise
            status='PASS' if all(v['status']=='PASS' for v in checks.values()) else 'FAIL'
            freeze(p,dict(status=status,model_id=mid,pod_id=a['pod_id'],checks=checks,seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),is_simulated=False,no_new_preferences=True))
            if status!='PASS':
                failure_coverage(store,cfg,mid,selected,scope)
                raise ValueError('GPU pilot failed; preserve report and stop')
            seal(run/mid/'PILOT_SEAL.json',[p,run/mid/'RUN_CONTRACT.json',started,launch]+list((run/mid/'pilot_checks').rglob('complete.json'))+list((run/mid/'receipts').rglob('complete.json')))
        else:
            if read(p)['status']!='PASS':raise ValueError('Prior pilot failed; no automatic retry')
            verify_seal(run/mid/'PILOT_SEAL.json')
    logical=[]
    for frame in FRAMES:
        pending=[]
        for row in selected:
            key=cache_key(cfg,mid,frame,row);prior=store.get(key)
            if prior is None:pending.append((key,row))
            elif prior['status']!='ok':raise ValueError('Failed/uncertain receipt retained; explicit new registered attempt needed')
        # Deduplicate physical passes without dropping any logical outcome IDs.
        unique={key:r for key,r in pending};items=list(unique.items())
        for k in range(0,len(items),cfg['batch_size']):
            chunk=items[k:k+cfg['batch_size']]
            try:dispatch(adapter,[r['text'] for key,r in chunk],frame,store,chunk,guard,mid=mid,cfg=cfg,run_id=run.name,batch_id=k//cfg['batch_size'])
            except Exception:
                failure_coverage(store,cfg,mid,selected,scope)
                raise
        for row in selected:
            entry=store.get(cache_key(cfg,mid,frame,row));logical.append(dict(entry,outcome_id=row['outcome_id'],source_partition=row['source_partition']))
    table(run/mid/('RM_SCORES_'+scope+'.csv'),logical)
    freeze(run/mid/('COVERAGE_'+scope+'.json'),dict(status='COMPLETE',logical_rows=len(logical),expected=len(selected)*2,scope=scope,physical_cached_receipts=len(list((run/mid/'receipts').glob('*/complete.json'))),new_preferences=0))
    freeze(launch.with_name(launch.stem+'_completion.json'),dict(status='COMPLETE',ended_at=now(),process_seconds=time.monotonic()-start,peak_gpu_bytes=torch.cuda.max_memory_allocated(),pod_billed_elapsed_seconds=(datetime.now(timezone.utc)-datetime.fromisoformat(a['pod_started_at_utc'])).total_seconds(),rate_usd_hr=a['gpu_rate_usd_hour'],account_invoice='NOT_YET_RECONCILED',pod_termination='MUST_BE_VERIFIED_EXTERNALLY_AFTER_DURABLE_SYNC'))
    seal(run/mid/('SCORE_SEAL_'+scope+'.json'),[run/mid/('RM_SCORES_'+scope+'.csv'),run/mid/('COVERAGE_'+scope+'.json'),run/mid/'RUN_CONTRACT.json',run/mid/'PILOT_SEAL.json',launch,launch.with_name(launch.stem+'_completion.json')]+[run/mid/'receipts'/cache_key(cfg,mid,frame,r)/'complete.json' for frame in FRAMES for r in selected])
    return dict(status='COMPLETE',scope=scope,model_id=mid,rows=len(logical))
