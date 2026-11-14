"""One identical-prompt retry for a known charged, invalid blind review.

No generation/model/pooling/statistical method changes. No unknown-usage retry.
The original review and method freeze remain immutable. At most one new call
per failed review; the standard preflight reserves a conservative two-call bound.
"""
import argparse
from datetime import datetime,timezone
import json
from pathlib import Path
import time

from feature_space_pilot.io import digest,file_hash
from feature_space_pilot.utility_validation.storage import freeze
from feature_space_pilot.utility_validation.method_appendix import live,semantic
from feature_space_pilot.utility_validation.method_appendix.core import read


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--plan',action='store_true');ap.add_argument('--execute-live',action='store_true');ap.add_argument('--preflight-hash');a=ap.parse_args()
    c=read('configs/utility_method_appendix_v2.json');out=Path(c['output_root']); fail=read(out/'semantic_review/validation_known_qa_failures.json'); jobs=[]
    if (out/'audit/target_unsealed.json').exists(): raise ValueError('No semantic QA retry after target unseal')
    sealed=read(out/'audit/method_freeze.json')
    if any(file_hash(p)!=h for p,h in sealed['files'].items()): raise ValueError('Frozen method changed')
    for f in fail:
        original=next(j for j in read(out/'semantic_review'/(f['plan']+'.json')) if j['job_id']==f['job_id'])
        j=dict(original,job_id=original['job_id']+'_knownqa1',known_quality_retry_of=original['job_id'],retry_call_limit=1)
        jobs.append(j)
    freeze(out/'semantic_review/validation_known_qa_retry_jobs.json',jobs)
    if a.plan:
        p=live.preflight(c,'judgment',jobs)
        print(json.dumps({k:p[k] for k in ('hash','n_jobs','upper_bound_usd')}));return
    if not a.execute_live: raise ValueError('Explicit --execute-live required')
    p=read(out/'budget/preflights'/a.preflight_hash/'preflight.json')
    if p['hash']!=a.preflight_hash or digest({k:v for k,v in p.items() if k!='hash'})!=p['hash'] or p['jobs']!=jobs or p['config_hash']!=digest(c): raise ValueError('Preflight mismatch')
    if (datetime.now(timezone.utc)-datetime.fromisoformat(p['created_at'])).total_seconds()>86400: raise ValueError('Stale preflight')
    key=live.credentials();book=live.Book(out,150,c['stage_caps'])
    if book.report()!=p['before']: raise ValueError('Liabilities changed; fresh preflight required')
    book.reserve_stage(p['hash'],p['bounds'],'judgment')
    for j,b in zip(jobs,p['bounds']):
        folder=out/'elicitation/receipts'/j['job_id'];freeze(folder/'request.json',j); started=time.monotonic()
        counted=live.request(live.count_payload_fields(j['payload']),key=key,endpoint='/responses/input_tokens')
        if type(counted.get('input_tokens'))!=int or counted['input_tokens']>b['input_bound']: raise ValueError('Unknown input count')
        freeze(folder/'count_0.json',counted); freeze(folder/'dispatched_0.json',dict(preflight=p['hash'],quality_retry_only=True))
        response=live.request(j['payload'],key=key);freeze(folder/'response_0.json',response)
        if response.get('service_tier')!='default': raise ValueError('Unknown service tier; reservation retained')
        amount=live.actual_cost(response['usage'],c['prices'][j['payload']['model']]);book.charge(j['job_id'],amount,response['usage'])
        raw,usage=live.parse_api_response(response)
        if usage['finish_reason']!='stop': raise ValueError('Single QA retry incomplete; no further retry')
        result=dict(job_id=j['job_id'],outcome_id=j['outcome_id'],variant=j['variant'],run=j['run'],value=json.loads(raw),usage=response['usage'],response_id=response.get('id'),latency_seconds=time.monotonic()-started,cost_usd=amount,attempt=0,known_quality_retry_of=j['known_quality_retry_of'])
        freeze(folder/'result.json',result);book.close(j['job_id'])
        semantic.ratings_from_result(c,j) # Fail closed again; never edit citations.
    # Same frozen annotation/adjudication function, with explicit receipt alias.
    first=read(out/'semantic_review/validation_jobs.json');second=read(out/'semantic_review/validation_second_jobs.json')
    replacement={j['known_quality_retry_of']:j for j in jobs}
    first=[replacement.get(j['job_id'],j) for j in first];second=[replacement.get(j['job_id'],j) for j in second]
    rr=semantic.annotate(c,first,second);freeze(out/'semantic_review/validation_ratings.json',rr)
    freeze(out/'semantic_review/validation_review_recovery.json',dict(replacements={k:v['job_id'] for k,v in replacement.items()},originals_preserved=True,payloads_identical=True,new_calls=len(jobs),targets_unsealed=False,method_change=False))
    print(json.dumps(dict(recovered_outcomes=len(rr),budget=book.report())))


if __name__=='__main__':main()
