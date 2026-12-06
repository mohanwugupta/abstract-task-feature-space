"""At-most-once paid requests with durable liabilities and exact baseline prompts."""
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path
import fcntl
import json
import os
import threading
import time

from utility_engineering_replication.common import read,freeze,canonical,digest
from feature_space_pilot.utility_validation.method_appendix.live import make_feature_job,credentials,request,count_payload_fields,actual_cost
from feature_space_pilot.clients import parse_api_response
from .inputs import ROOT,SEMANTIC,sha,baseline_records
from .inference import validate_features

PRICES=dict(input=.10,cached=.01,cache_write=.125,output=.50)


def make_job(outcome,run):
    if run not in (1,2):raise ValueError('Two independent baseline calls only')
    # Explicit allowlist; metadata including utilities/categories never enters a request.
    j=make_feature_job(dict(outcome_id=outcome['outcome_id'],outcome_text=outcome['outcome_text']),'C8',run)
    j['version']='luna_transfer_baseline_v1';j.pop('job_id')
    j['job_id']='lft_'+digest(j)[:32]
    return j


class Journal:
    def __init__(self,root,*,cap,approved,live):
        if not 0<cap<=approved<=200:raise ValueError('Explicit remaining-generations authorization is at most $200')
        self.root=Path(root);self.path=self.root/'ledger.jsonl';self.cap=cap;self.live=live

    def state(self):
        rows={}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r=json.loads(line);jid=r['job_id']
                if r['event']=='reserve':
                    if jid in rows:raise ValueError('Duplicate durable request identity')
                    rows[jid]=r
                else:rows[jid]=dict(rows[jid],**r)
        return rows

    def report(self):
        s=self.state();settled=sum(r.get('cost',0) for r in s.values());reserved=sum(r['bound']-r.get('cost',0) for r in s.values() if r['event']!='complete')
        return dict(cap_usd=self.cap,settled_usd=settled,reserved_or_unknown_usd=reserved,accounted_usd=settled+reserved,requests=len(s),complete=sum(r['event']=='complete' for r in s.values()))

    def _append(self,row,check):
        self.root.mkdir(parents=True,exist_ok=True)
        with (self.root/'ledger.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX);s=self.state();check(s)
            with self.path.open('a') as f:f.write(canonical(dict(row,at=datetime.now(timezone.utc).isoformat()))+'\n');f.flush();os.fsync(f.fileno())

    def reserve(self,jid,bound):
        if not self.live:raise ValueError('Explicit --execute-live required')
        if not bound>0:raise ValueError('Positive liability required')
        def check(s):
            if jid in s:raise ValueError('Already charged, successful, or unknown: cannot redispatch '+jid)
            total=sum(r.get('cost',0) if r['event']=='complete' else r['bound'] for r in s.values())
            if total+bound>self.cap:raise ValueError('Authorized budget exceeded')
        self._append(dict(event='reserve',job_id=jid,bound=bound),check)

    def finish(self,jid,cost,usage):
        def check(s):
            if jid not in s or s[jid]['event']!='reserve' or not 0<=cost<=s[jid]['bound']:raise ValueError('Invalid settlement; keep unknown liability')
        self._append(dict(event='complete',job_id=jid,cost=cost,usage=usage),check)


def prepare(d):
    cached={}
    for r in d.records:
        if r['variant']=='C8' and r['run'] in (1,2):cached.setdefault(r['outcome_id'],[]).append(r)
    jobs=[];coverage=[];parity=[]
    for o in d.crosswalk:
        oid=o['outcome_id'];have=cached.get(oid,[])
        if have:
            for r in baseline_records(have):
                expected=make_job(dict(outcome_id=oid,outcome_text=o['description']),r['run'])['payload']
                if r.get('native_receipt'):
                    raw=read(r['native_receipt']);q=raw['job'];prompt=q['prompt'];settings=q['settings']
                    ok=prompt['system']==expected['input'][0]['content'] and prompt['user']==expected['input'][1]['content'] and settings['model_id']==expected['model'] and settings['reasoning_effort']==expected['reasoning']['effort'] and settings['max_output_tokens']==expected['max_output_tokens']
                    receipt=r['native_receipt']
                else:
                    path=SEMANTIC/'elicitation/receipts'/r['job_id']/'request.json';q=read(path);ok=q['payload']==expected;receipt=str(path)
                if not ok:raise ValueError('Cached baseline prompt/config parity failed '+r['job_id'])
                parity.append(dict(job_id=r['job_id'],receipt=receipt,payload_parity=True))
        else:
            jobs.extend(make_job(dict(outcome_id=oid,outcome_text=o['description']),run) for run in (1,2))
        coverage.append(dict(id=o['id'],outcome_id=oid,cached_calls=len(have),missing_calls=0 if have else 2,baseline_features=sum(len(r['features']) for r in have)))
    from .inputs import table
    table(ROOT/'corpus510/initial_coverage.csv',coverage)
    freeze(ROOT/'corpus510/cached_parity.json',parity)
    freeze(ROOT/'corpus510/jobs.json',jobs)
    spec=dict(model='gpt-6-luna',baseline='C8x2',source_frozen_method='artifacts/utility_validation/screening_v1/frozen_method.json',source_sha256=sha('artifacts/utility_validation/screening_v1/frozen_method.json'),template=read('artifacts/utility_validation/screening_v1/frozen_method.json')['templates']['C'],job_hash=digest(jobs),cached_outcomes=sum(r['cached_calls']==2 for r in coverage),missing_outcomes=sum(r['missing_calls']==2 for r in coverage),new_calls=len(jobs),qa_original_ids=sorted([o['id'] for o in sorted(d.crosswalk,key=lambda r:digest(['utility-blind-QA-20261113',r['id']]))[:24]]),fallback='Both successful lists empty: use original text vector as one explicitly marked synthetic fallback row. Missing/invalid/unknown receipts are NOT empty lists and block final fitting.',max_attempts=1,automatic_retries=0,no_generation_of_novel_outcomes=True)
    freeze(ROOT/'corpus510/generation_spec.lock.json',spec)
    return jobs,spec


def preflight(jobs,*,network=False):
    if not (ROOT/'freeze/PHASE2_SEAL.json').exists():raise ValueError('Phase 2 must be closed before expansion')
    destination=ROOT/'corpus510/budget'/('preflight_live_v2.json' if network else 'preflight_offline_v2.json')
    if destination.exists():
        existing=read(destination)
        if existing['jobs_sha256']!=digest(jobs) or existing['date']!=datetime.now(timezone.utc).date().isoformat():raise ValueError('Stale/mismatched preflight; requires a new versioned preflight')
        if network and sha(ROOT/'corpus510/budget/model_identity.json')!=existing['model_identity_sha256']:raise ValueError('Identity seal changed')
        return existing
    bounds=[]
    for j in jobs:
        ni=len(canonical(j['payload']).encode())+256
        # Reserve the highest current cache-write rate; output includes reasoning.
        bounds.append(dict(job_id=j['job_id'],input_bound=ni,output_bound=j['payload']['max_output_tokens'],bound=(ni*max(PRICES['input'],PRICES['cache_write'])+j['payload']['max_output_tokens']*PRICES['output'])/1e6))
    today=datetime.now(timezone.utc).date().isoformat()
    verified=read(ROOT/'corpus510/budget/price_verification.json')
    if verified['verified_date']!=today or verified['short_context_prices_usd_per_million']!={'input':.10,'cached_input':.01,'cache_write_30m':.125,'output_including_reasoning':.50}:raise ValueError('Fresh official-price verification required')
    p=dict(model='gpt-6-luna',prices_usd_per_million=PRICES,price_source='https://developers.openai.com/api/docs/pricing',model_source='https://developers.openai.com/api/docs/models/gpt-6-luna',date=today,created_at_utc=datetime.now(timezone.utc).isoformat(),generation_code_sha256=sha(__file__),price_verification_sha256=sha(ROOT/'corpus510/budget/price_verification.json'),cap_usd=200,authorization='User: feel free to spend up to $200 for the remaining generations needed',jobs_sha256=digest(jobs),n_jobs=len(jobs),bounds=bounds,upper_bound_usd=sum(r['bound'] for r in bounds),max_attempts=1,live_identity_verified=network)
    if network:
        identity=request(None,key=credentials(),endpoint='/models/gpt-6-luna',method='GET')
        if identity.get('id')!='gpt-6-luna':raise ValueError('Requested exact model unavailable')
        freeze(ROOT/'corpus510/budget/model_identity.json',identity)
        p['model_identity_sha256']=sha(ROOT/'corpus510/budget/model_identity.json')
    p['hash']=digest(p)
    freeze(destination,p)
    return p


def execute(jobs,p,*,live=False,workers=8):
    if not live or not p['live_identity_verified'] or p['jobs_sha256']!=digest(jobs) or p['hash']!=digest({k:v for k,v in p.items() if k!='hash'}):raise ValueError('Explicit live flag and verified immutable preflight required')
    if sha(ROOT/'corpus510/budget/model_identity.json')!=p['model_identity_sha256']:raise ValueError('Identity seal changed')
    age=(datetime.now(timezone.utc)-datetime.fromisoformat(p['created_at_utc'])).total_seconds()
    if not 0<=age<=24*3600 or p['date']!=datetime.now(timezone.utc).date().isoformat() or p['generation_code_sha256']!=sha(__file__):raise ValueError('Stale preflight or generation implementation changed')
    if sha(ROOT/'corpus510/budget/price_verification.json')!=p['price_verification_sha256']:raise ValueError('Price verification changed')
    book=Journal(ROOT/'corpus510/budget',cap=p['cap_usd'],approved=200,live=live);key=credentials();bounds={r['job_id']:r for r in p['bounds']};stop=threading.Event();prior=book.state()
    # Unknown/reserved identities require evidence review, never implicit retry.
    unknown=[j['job_id'] for j in jobs if j['job_id'] in prior and prior[j['job_id']]['event']!='complete']
    if unknown:raise ValueError('Prior unknown liabilities require review: '+str(unknown))
    pending=[j for j in jobs if j['job_id'] not in prior]
    liability=sum(r.get('cost',0) for r in prior.values())+sum(bounds[j['job_id']]['bound'] for j in pending)
    if liability>200:raise ValueError('Full-stage liability exceeds authorization')
    def run(j):
        if stop.is_set():return
        jid=j['job_id'];folder=ROOT/'corpus510/generation_receipts'/jid
        freeze(folder/'request.json',j)
        counted=request(count_payload_fields(j['payload']),key=key,endpoint='/responses/input_tokens')
        freeze(folder/'count.json',counted)
        ni=counted.get('input_tokens')
        if type(ni)!=int or ni>bounds[jid]['input_bound']:raise ValueError('Input token count outside preflight envelope')
        book.reserve(jid,bounds[jid]['bound'])
        try:
            freeze(folder/'dispatched.json',dict(preflight=p['hash'],at=datetime.now(timezone.utc).isoformat()))
            response=request(j['payload'],key=key)
            freeze(folder/'response.json',response)
            if response.get('model')!='gpt-6-luna' or response.get('service_tier')!='default':raise ValueError('Unexpected model/service tier')
            raw,usage=parse_api_response(response)
            cost=actual_cost(response.get('usage',{}),PRICES)
            if usage['finish_reason']!='stop':raise ValueError('Incomplete generation; preserve liability')
            value=json.loads(raw);features=validate_features(value)
            if value['outcome_id']!=j['outcome_id']:raise ValueError('Wrong outcome ID')
            freeze(folder/'result.json',dict(job_id=jid,outcome_id=j['outcome_id'],run=j['run'],variant='C8',features=features,value=value,usage=response['usage'],cost_usd=cost,response_id=response['id'],prompt_hash=digest(j['payload'])))
            book.finish(jid,cost,response['usage'])
            print('COMPLETE',jid,round(cost,7),flush=True)
        except Exception as e:
            stop.set();freeze(folder/'failure.json',dict(error_type=type(e).__name__,error=str(e)[:400],unknown_liability_preserved=True,automatic_retry=False));raise
    errors=[]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for f in as_completed([pool.submit(run,j) for j in pending]):
            try:f.result()
            except Exception as e:stop.set();errors.append(str(e))
    freeze(ROOT/'corpus510/budget'/('execution_'+digest(book.report())[:16]+'.json'),dict(errors=errors,**book.report()))
    if errors:raise ValueError('Generation stopped: '+str(errors[:5]))
    return book.report()
