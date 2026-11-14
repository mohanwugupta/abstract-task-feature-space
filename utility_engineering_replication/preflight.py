"""Unpaid preflight and immutable method/configuration receipts."""
from pathlib import Path
import math
import numpy as np

from .common import read,freeze,digest,file_hash,canonical
from .upstream import load,roster,plan_counts,COMMIT
from .engine import initial_graph
from .transport import payload,bound


def run(config):
    root=Path(config['output_root']);rr=roster();u=load();counts=plan_counts(len(rr))
    identity=read(root/'preflight/model_catalog.json') if (root/'preflight/model_catalog.json').exists() else None
    # Catalog evidence does not prove Responses endpoint/settings compatibility.
    chosen=(identity or {}).get('chosen_model_id');prices=dict(input=.10,cached_input=.01,output=.50)
    g=initial_graph(config);pairs=g.sample_regular_graph(config['degree'],seed=config['seed'])
    frozen=dict(pairs=[list(p) for p in pairs],holdout_pairs=[list(p) for p in sorted(g.holdout_edge_indices)],seed=config['seed'])
    freeze(root/'preflight/initial_edge_plan.json',frozen)
    lengths=[]
    for a,b in pairs:
        prompt=u.template.format(option_A=rr[a]['description'],option_B=rr[b]['description'])
        lengths.append(len(canonical(payload(config,config['requested_model_id'],prompt)['input']).encode())+256)
    # All outcomes are fixed. The longest two source descriptions give a true
    # conservative byte-count ceiling across every possible original pair.
    longest=sorted(rr,key=lambda r:len(canonical(r['description']).encode()),reverse=True)[:2]
    prompt=u.template.format(option_A=longest[0]['description'],option_B=longest[1]['description'])
    maximum=max(len(canonical(payload(config,config['requested_model_id'],prompt)['input']).encode())+256,max(lengths))
    scenarios=[dict(input_tokens_per_response=i,output_tokens_per_response=10,
        main_cost_usd=counts['independent_samples']*(i*prices['input']+10*prices['output'])/1e6) for i in [100,200,400]]
    estimate=dict(status='Blocked before paid execution',budget_authorized_usd=0,generation_calls=0,
        counts=counts,pilot_choices=config['pilot_pairs']*20,pilot_isolated_from_main=True,
        requested_model_id=config['requested_model_id'],chosen_model_id=chosen,
        requested_available=(identity or {}).get('requested_listed'),identity_evidence_sha256=file_hash(root/'preflight/model_catalog.json') if identity else None,
        endpoint_settings_compatibility='UNTESTED; requires separately approved pilot',
        fallback_price_scenario_only=dict(model_id='gpt-6-luna',prices_usd_per_million=prices,source='https://developers.openai.com/api/docs/models/gpt-6-luna',checked_date='2026-11-12',approved=False),
        requested_model_price='Unknown; do not infer from the fallback',token_scenarios=scenarios,
        reservation_bound=dict(input_tokens_per_request_ceiling=maximum,output_tokens_per_request_ceiling=10,
            main_usd=counts['independent_samples']*(maximum*prices['input']+10*prices['output'])/1e6,
            pilot_usd=120*(maximum*prices['input']+10*prices['output'])/1e6,
            method='UTF-8 byte-count ceiling plus 256 framing tokens; input framing must be checked against actual pilot usage. No cache discount assumed. Output includes reasoning. Not an invoice guarantee.'),
        latency_scenarios=[dict(seconds_per_request=s,concurrency=30,ideal_main_hours=counts['independent_samples']*s/30/3600) for s in [1,3,10]],
        rpm_scenarios=[dict(requests_per_minute=r,main_hours=counts['independent_samples']/r/60) for r in [100,500,1000]],
        rate_limits='Account-specific RPM/TPM and latency unverified. Optimizer and request-wave overhead increase wall time.',
        blockers=['gpt-6.1-luna returned 404 and is not listed; do not silently substitute gpt-6-luna.',
                  'No new paid budget or fallback approval.',
                  'Responses compatibility of reasoning=none, temperature=1 and max_output_tokens=10 requires a separately approved 120-choice pilot.',
                  'Paper N=500 cohort unresolved; verified main code and archived roster have 510.'])
    freeze(root/'preflight/estimate.json',estimate)
    lock=dict(status='Phase 0 only; no paid run approved',config=config,config_sha256=digest(config),upstream_commit=COMMIT,
        chosen_model_id=None,snapshot=None,requested_model_id=config['requested_model_id'],provider=config['provider'],endpoint=config['base_url']+config['endpoint'],
        source_roster_sha256=digest(rr),prompt_sha256=digest(u.template),system_message_sha256=digest(config['system_message']),
        environment=read(root/'audit/environment.json'),approved_budget_usd=0,authorization=None,
        identity_evidence_sha256=estimate['identity_evidence_sha256'],compatibility='Not tested by paid generation',
        scientific_policy='Use exact code-defined 510, no new outcomes; freeze both fits before observed holdout; segregate pseudolabels.')
    freeze(root/'RUN_CONFIG.lock.json',lock)
    return estimate
