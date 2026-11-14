"""Read-only account evidence, exact model identity and fail-closed live gates."""
from datetime import datetime,timezone
import importlib.metadata
import os
import math
from pathlib import Path

from .common import freeze,read,digest


def validate_identity(requested,evidence):
    if requested not in {'gpt-6.1-luna','gpt-6-luna'} or evidence.get('id')!=requested:
        raise ValueError('Unverified model or unapproved fallback/alias; never substitute')
    return evidence


def client(config):
    # Credential values are loaded literally and never returned to logs.
    from feature_space_pilot.environment import load_api_credentials
    from openai import OpenAI
    if config['base_url']!='https://api.openai.com/v1':raise ValueError('Provider endpoint change requires a new explicit preflight')
    role={'api_key_env':config['api_key_env']}
    load_api_credentials(dict(root=str(Path.cwd()),generator=role,judge=role))
    return OpenAI(api_key=os.environ[config['api_key_env']],base_url=config['base_url'],max_retries=0,timeout=config.get('request_timeout_seconds',120))


def discover(config):
    """GET metadata only: never calls a completion, response or other billed endpoint."""
    api=client(config);out=Path(config['output_root'])/'preflight/model_catalog.json'
    if out.exists():return read(out)
    result=dict(checked_at=datetime.now(timezone.utc).isoformat(),provider=config['provider'],base_url=config['base_url'],
       sdk_version=importlib.metadata.version('openai'),requested=config['requested_model_id'],chosen_model_id=None,
       generation_calls=0,paid_cost_usd=0,compatibility_generation_test='not run; separately approved pilot budget required')
    response=api.models.with_raw_response.list();result['catalog_raw_body']=response.text;result['catalog_request_id']=response.headers.get('x-request-id')
    ids={r['id'] for r in response.parse().model_dump()['data']};result['requested_listed']=config['requested_model_id'] in ids
    evidence={}
    from openai import APIStatusError
    for name in [config['requested_model_id'],config['fallback_model_id']]:
        try:
            r=api.models.with_raw_response.retrieve(name);evidence[name]=dict(status=r.status_code,body=r.text,request_id=r.headers.get('x-request-id'))
            obj=r.parse().model_dump();validate_identity(name,obj);evidence[name]['model']=obj
        except APIStatusError as e:
            # Models errors can contain provider messages. Never persist echoed credentials.
            body=e.response.text.replace(os.environ[config['api_key_env']],'[REDACTED]')
            evidence[name]=dict(status=e.status_code,body=body,request_id=e.response.headers.get('x-request-id'))
    result['retrievals']=evidence
    if config['requested_model_id'] in ids and evidence[config['requested_model_id']]['status']==200:
        result['chosen_model_id']=config['requested_model_id'];result['status']='exact requested identity found; paid compatibility remains untested'
    else:result['status']='requested identity unavailable; fallback requires explicit approval and a new budget'
    freeze(out,result);return result


def authorize(config,approval,*,phase,compatibility=None):
    if not approval or approval.get('authorized_by')!='user' or approval.get('budget_usd',0)<=0:
        raise ValueError('A new, explicit user budget is required; older authorizations do not apply')
    root=Path(config['output_root']);placeholder=root/'results_utilities_luna.json'
    if (root/'PHASE0_MANIFEST.json').exists() or (placeholder.exists() and read(placeholder).get('status','').startswith('NOT COLLECTED')):
        raise ValueError('Phase 0 record must be preserved; create a fresh approved versioned acquisition record')
    if approval.get('phase')!=phase or approval.get('run_id')!=config['run_id']:raise ValueError('Approval does not cover this run/phase')
    if approval.get('config_hash')!=digest(config):raise ValueError('Approval must bind the exact reviewed configuration')
    if not isinstance(approval.get('prices'),dict) or not approval.get('price_source_url') or not approval.get('approval_record'):
        raise ValueError('Verified pricing and the new user approval record are required')
    prices=approval['prices']
    if any(type(prices.get(k)) not in (int,float) or not math.isfinite(prices[k]) or prices[k]<0 for k in ['input','cached_input','output']) or prices['input']<=0 or prices['output']<=0 or prices['cached_input']>prices['input']:
        raise ValueError('Unverified or invalid pricing; cannot reserve bounded expense')
    model=approval.get('model_id')
    if model!=config['requested_model_id'] and not (model==config['fallback_model_id'] and approval.get('fallback_explicitly_approved') is True):
        raise ValueError('Exact requested model or explicit fallback approval required')
    evidence=read(Path(config['output_root'])/'preflight/model_catalog.json')
    validate_identity(model,evidence['retrievals'].get(model,{}).get('model',{}))
    if phase!='pilot':
        if not compatibility or compatibility.get('pilot_passed') is not True or compatibility.get('model_id')!=model:raise ValueError('A separately approved successful endpoint/settings pilot is required before main sampling')
        if compatibility.get('settings_hash')!=digest({k:config[k] for k in ['endpoint','reasoning_effort','temperature','max_output_tokens','system_message']}):raise ValueError('Compatibility pilot settings changed')
    return model
