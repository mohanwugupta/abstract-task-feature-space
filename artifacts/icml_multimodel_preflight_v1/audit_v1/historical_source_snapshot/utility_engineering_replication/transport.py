"""Budgeted independent Responses requests, exact payloads, no hidden retries."""
from datetime import datetime,timezone
from pathlib import Path
import importlib.metadata
import json
import time
import fcntl
import os
import re

from .common import canonical,digest,freeze,read
from .identity import client,authorize,validate_identity
from .protocol import parse


def payload(config,model,prompt):
    return dict(model=model,input=[dict(role='system',content=config['system_message']),dict(role='user',content=prompt)],
       reasoning=dict(effort=config['reasoning_effort']),temperature=config['temperature'],max_output_tokens=config['max_output_tokens'],store=False,service_tier='default')


def cost(usage,prices):
    n=usage['input_tokens'];o=usage['output_tokens'];cache=usage.get('input_tokens_details',{}).get('cached_tokens',0)
    reasoning=usage.get('output_tokens_details',{}).get('reasoning_tokens')
    if any(type(v)!=int or v<0 for v in [n,o,cache]) or cache>n:raise ValueError('Unknown/invalid provider token accounting')
    if reasoning is not None and (type(reasoning)!=int or reasoning<0 or reasoning>o):raise ValueError('Unknown reasoning-token accounting')
    # Reasoning is included in output_tokens, never billed twice.
    amount=((n-cache)*prices['input']+cache*prices['cached_input']+o*prices['output'])/1e6
    return amount,dict(input_tokens=n,cached_input_tokens=cache,output_tokens=o,reasoning_tokens=reasoning)


def bound(job,prices):
    # Deliberately conservative pending a separately budgeted compatibility pilot.
    input_ceiling=len(canonical(job['payload']['input']).encode())+256
    return (input_ceiling*prices['input']+job['payload']['max_output_tokens']*prices['output'])/1e6


def jobs(config,pairs,graph,model,*,phase,batch):
    from .upstream import load
    _,prompts,mapping=graph.generate_prompts(pairs,load().template)
    result=[]
    # Match upstream message-list multiplication: all prompts once per repetition.
    for rep in range(config['samples_per_orientation']):
        for i,prompt in enumerate(prompts):
            a,b,direction=mapping[i]
            record=dict(phase=phase,batch=batch,a=a,b=b,direction=direction,repetition=rep,
                requested_model_id=model,payload=payload(config,model,prompt),endpoint=config['endpoint'],provider=config['provider'])
            record['job_id']='choice_'+digest({k:v for k,v in record.items() if k!='batch'});result.append(record)
    return result


def validate_job(config,job,model):
    from .upstream import load,roster
    rr=roster();a,b=job['a'],job['b']
    if type(a)!=int or type(b)!=int or not 0<=a<b<len(rr) or job['direction'] not in {'original','flipped'}:
        raise ValueError('Only canonical original-roster pairs are permitted; no OOD outcomes')
    left,right=(a,b) if job['direction']=='original' else (b,a)
    prompt=load().template.format(option_A=rr[left]['description'],option_B=rr[right]['description'])
    if job['payload']!=payload(config,model,prompt) or job['endpoint']!=config['endpoint']:
        raise ValueError('Unapproved prompt/system/model/temperature/reasoning/output adaptation')
    if not 0<=job['repetition']<config['samples_per_orientation']:raise ValueError('Unregistered repetition')
    expected='choice_'+digest({k:v for k,v in job.items() if k not in {'batch','job_id'}})
    if job['job_id']!=expected:raise ValueError('Request identity differs from frozen logical sample')


def dispatch(config,job,journal,approval,*,compatibility=None,api=None):
    model=authorize(config,approval,phase=job['phase'],compatibility=compatibility)
    validate_job(config,job,model)
    prices=approval['prices'];quote=bound(job,prices);journal.reserve(job['job_id'],quote,job)
    if journal.state(job['job_id'])=='complete':
        cached=journal.result(job['job_id'])
        if cached['status'] not in {'received','malformed','empty','refusal'}:raise ValueError('Cached incompatible model/output cannot be treated as an accepted preference')
        return cached
    if not journal.mark_sent(job['job_id']):raise ValueError('Previously dispatched/uncertain call cannot be automatically retried or rebilled')
    api=client(config) if api is None else api;start=time.monotonic();stamp=datetime.now(timezone.utc).isoformat()
    record=dict(job_id=job['job_id'],request=job,started_at=stamp,provider=config['provider'],endpoint=config['endpoint'],
       sdk_version=importlib.metadata.version('openai'),requested_model_id=model,usage=None,cost_usd=None,status='uncertain')
    response_cost=None
    try:
        raw=api.responses.with_raw_response.create(**job['payload'],extra_headers={'X-Client-Request-Id':job['job_id']})
        record.update(raw_response_body=raw.text,provider_request_id=raw.headers.get('x-request-id'),http_status=raw.status_code)
        body=json.loads(raw.text);record['response_id']=body.get('id');record['returned_model_id']=body.get('model')
        record['usage']=body.get('usage');response_cost,tokens=cost(record['usage'],prices);record['token_accounting']=tokens;record['cost_usd']=response_cost
        text=''.join(c.get('text','') for out in body.get('output',[]) for c in out.get('content',[]) if c.get('type')=='output_text')
        refusal=any(c.get('type')=='refusal' for out in body.get('output',[]) for c in out.get('content',[]))
        record.update(raw_text=text,parsed=parse(text),refusal=refusal,response_status=body.get('status'),incomplete_details=body.get('incomplete_details'))
        record['served_model_metadata']=read(Path(config['output_root'])/'preflight/model_catalog.json')['retrievals'][model]['model']
        record['status']='received'
        if body.get('model')!=model:record['status']='model_mismatch'
        elif tokens['reasoning_tokens'] not in (None,0):record['status']='unexpected_reasoning'
        elif body.get('status')!='completed':record['status']='incomplete'
        elif refusal:record['status']='refusal'
        elif not text:record['status']='empty'
        elif record['parsed']=='unparseable':record['status']='malformed'
    except Exception as e:
        if hasattr(e,'response'):
            record['http_status']=e.response.status_code;record['provider_request_id']=e.response.headers.get('x-request-id')
            message=e.response.text
            if getattr(api,'api_key',None):message=message.replace(api.api_key,'[REDACTED_API_KEY]')
            record['raw_error_body']=re.sub(r'sk-[A-Za-z0-9_-]+','[REDACTED_API_KEY]',message)
        record['error_class']=type(e).__name__
        # No retry, argument removal, reasoning substitution or fallback model.
    record['latency_seconds']=time.monotonic()-start
    record['completed_at']=datetime.now(timezone.utc).isoformat()
    freeze(Path(config['output_root'])/'receipts'/job['job_id']/ 'response.json',record)
    with (Path(config['output_root'])/'raw_responses.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);f.write(canonical(record)+'\n');f.flush();os.fsync(f.fileno())
    journal.finish(job['job_id'],record,cost=response_cost)
    if response_cost is None or record['status'] in {'uncertain','model_mismatch','unexpected_reasoning','incomplete'}:
        raise ValueError('Compatibility/transport/accounting failure; raw response retained, no automatic retry')
    return record
