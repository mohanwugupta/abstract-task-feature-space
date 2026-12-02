"""Offline tokenizer interfaces, metadata checks and the unpaid launch report."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,numpy as np
from .core import *
from .adapter import messages,render

def reference_extension(out):
    out=Path(out)
    if (out/'SOURCE_REFERENCE_SEAL.json').exists():verify_seal(out/'SOURCE_REFERENCE_SEAL.json');return
    old=ROOT/'artifacts/utility_nonlinear_choice_v1'
    rr=[r for r in rows(old/'original/PREDICTIONS.csv') if r['model'] in ['R0_dense_L','R1_dense_L','R2_dense_L']]
    # Independently replay source definitions before freezing this export.
    from scipy.special import expit
    from .evaluate import source_pair
    split=read(out/'SPLIT_CONTRACT.json');fold={int(k):v for k,v in split['outcome_category_fold'].items()};arch=rows(old/'METRICS.csv');checks=[]
    for model in ['R0_dense_L','R1_dense_L','R2_dense_L']:
        for panel in ['edge','category','both_unseen']:
            selected=[r for r in rr if r['model']==model and (r['panel']=='edge' if panel=='edge' else r['panel'].startswith('category')) and (panel!='both_unseen' or fold[int(r['a'])]==fold[int(r['b'])]==split['reserved_edge_owner_fold'][r['pair']])];groups=defaultdict(list)
            for r in selected:groups[r['pair']].append(r)
            vv=[]
            for v in groups.values():
                n=np.array([float(r['n']) for r in v]);y=np.array([float(r['k'])/float(r['n']) for r in v]);z=np.array([float(r['eta']) for r in v]);p=expit(z);w=n/n.sum();rate=float(w@y);prob=float(w@p)
                vv.append(dict(loss=float(w@(np.logaddexp(0,z)-y*z)),brier=float(w@(y*(1-p)**2+(1-y)*p*p)),accuracy=None if rate==.5 else float((prob>.5)==(rate>.5))))
            ref=next(r for r in arch if r['dataset']=='original' and r['panel']==panel and r['model']==model and r['calibration']=='raw');err={key:abs(float(np.mean([v[field] for v in vv if v[field] is not None]))-float(ref[key])) for key,field in [('log_loss','loss'),('brier','brier'),('majority_accuracy','accuracy')]}
            if max(err.values())>1e-12:raise ValueError('Historical source metric parity failed')
            checks.append(dict(model=model,panel=panel,pairs=len(groups),errors=err))
    wanted=['panel','model','pair','a','b','q','k','n','eta']
    payload=dict(role='evaluation_only_historical_baselines',predictions=[{k:r[k] for k in wanted} for r in rr],metrics=rows(old/'METRICS.csv'),source_hashes={str(old/p):sha(old/p) for p in ['original/PREDICTIONS.csv','METRICS.csv']})
    freeze(out/'SOURCE_EVAL_BASELINES.json',payload);freeze(out/'SOURCE_REFERENCE_PARITY.json',dict(status='PASS',checks=checks,max_error=max(max(r['errors'].values()) for r in checks)))
    seal(out/'SOURCE_REFERENCE_SEAL.json',[out/'SOURCE_EVAL_BASELINES.json',out/'SOURCE_REFERENCE_PARITY.json'],stage='preflight reference export; forbidden to source-only fitter')

def tokenize(out):
    out=Path(out)
    if (out/'TOKENIZATION_SEAL.json').exists():verify_seal(out/'TOKENIZATION_SEAL.json');return read(out/'TOKENIZATION_REPORT.json')
    from transformers import AutoTokenizer
    cfg=settings();roster=read(out/'OUTCOME_ROSTER.json')['rows'];allrows=[];reports={}
    for mid,spec in cfg['models'].items():
        path=PACKAGE/'model_metadata'/mid
        for name,entry in spec['metadata_files'].items():
            if sha(path/name)!=entry['sha256']:raise ValueError('Downloaded metadata/tokenizer changed')
        tok=AutoTokenizer.from_pretrained(str(path),local_files_only=True,trust_remote_code=False)
        if tok.pad_token_id!=spec['pad_token_id']:raise ValueError('Pinned model/tokenizer pad ID mismatch')
        current=[]
        for frame in FRAMES:
            for r in roster:
                m=messages(r['text'],frame);formatted=tok.apply_chat_template(m,tokenize=False,add_generation_prompt=False)
                if r['text'] not in formatted:raise ValueError('Template changes literal outcome '+r['outcome_id'])
                trace=render(tok,r['text'],frame,cfg['primary_max_length'])
                # Card's explicit BOS-removal followed by ordinary tokenization.
                stripped=formatted[len(tok.bos_token):] if tok.bos_token and formatted.startswith(tok.bos_token) else formatted
                reference=tok(stripped,add_special_tokens=True,truncation=False)['input_ids']
                if trace['input_ids']!=reference:raise ValueError('Direct chat tokenization differs from model-card reference')
                row=dict(model_id=mid,framing_id=frame,outcome_id=r['outcome_id'],text_sha256=r['text_sha256'],input_sha256=trace['input_sha256'],formatted_sha256=hashlib.sha256(formatted.encode()).hexdigest(),formatted_token_count=trace['formatted_token_count'],input_ids=trace['input_ids'],no_system=True,add_generation_prompt=False,contains_empty_think='<think>\n\n</think>' in formatted,truncated=False)
                allrows.append(row);current.append(row)
        reports[mid]=dict(status='PASS',revision=spec['revision'],tokenizer_revision=spec['tokenizer_revision'],rows=len(current),max_token_count=max(r['formatted_token_count'] for r in current),min_token_count=min(r['formatted_token_count'] for r in current),pad_token_id=tok.pad_token_id,bos_token_id=tok.bos_token_id,empty_think_rows=sum(r['contains_empty_think'] for r in current),reference_card_token_ids_identical=True,no_weights_loaded=True)
    text(out/'TOKEN_TRACES.jsonl',''.join(canonical(r)+'\n' for r in allrows));freeze(out/'TOKENIZATION_REPORT.json',dict(status='PASS',models=reports,logical_rows=len(allrows),maximum_length=cfg['primary_max_length'],model_scores='NOT_RUN'))
    seal(out/'TOKENIZATION_SEAL.json',[out/'TOKEN_TRACES.jsonl',out/'TOKENIZATION_REPORT.json',PACKAGE/'configs/scoring_v1.json',PACKAGE/'configs/scoring_v1.yaml',out/'OUTCOME_ROSTER.json'],model_weights_loaded=False)
    return read(out/'TOKENIZATION_REPORT.json')


def report(out=DEFAULT):
    out=Path(out);verify_seal(out/'DATA_SEAL.json');reference_extension(out);tok=tokenize(out);cfg=settings();audit=read(out/'SOURCE_AUDIT.json');models=read(PACKAGE/'model_metadata/MODELS.lock.json')
    storage=sum(sum(x.get('lfs',{}).get('size',x.get('size',0)) for x in v['weight_files']) for v in models.values())/1e9
    estimate=dict(status='PLANNING_ONLY_NOT_A_QUOTE',public_prices_url='https://www.runpod.io/pricing',price_checked_client_date='2026-12-01',gpu_options_usd_hr={'RTX A5000 24GB':.27,'RTX 3090 24GB':.50,'RTX 4090 24GB':.89,'A40 48GB escalation only':.59},candidate='Cheapest available 24GB with adequate host RAM and attached approved volume; availability unverified',minimum_weight_storage_gb=storage,planning_storage_allowance_gb=40,network_storage_usd_gb_month=.07,storage_retention_proposal_days=30,proposed_max_billable_hours=2,compute_range_usd=[.54,1.78],container_disk_100gb_2h_usd=100*.10*2/(30*24),incremental_persistent_storage_40gb_30days_usd=2.8,liability_at_highest_24gb_rate_with_30day_storage_and20pct_reserve_usd=1.2*(1.78+100*.10*2/(30*24)+2.8),budget_authorized=False,clock_estimate='Unmeasured: about 30–90 minutes including sequential loads/pilot/full. Re-estimate from pilot before full; no throughput claim.',billing_warning='Process timeout does not terminate a Pod; independent verified billing autostop required. Persistent storage continues until maintainer-approved removal/retention expiry.')
    freeze(out/'COST_ESTIMATE.json',estimate)
    gates=dict(implementation_offline='TESTS_PENDING_OR_SEPARATE_RECORD',data_inventory='PASS',historical_parity='PASS',model_tokenizer_pinning='PASS',tokenizer_reference_parity='PASS',gpu_pilot='NOT_RUN',full_reward_scoring='NOT_RUN',source_calibration='NOT_RUN',test_evaluation='NOT_RUN',shared_pool_registry='BOTH_TARGETS_ABSENT_AT_PINNED_INFRA_COMMIT',shared_pool_mount='NOT_CHECKED_NO_ACCOUNT_OR_MOUNT',maintainer_model_approval='REQUIRED',researcher_license_review='REQUIRED',checkpoint_download_permission='NOT_GRANTED',new_paid_compute_budget='NOT_GRANTED',live_launch='BLOCKED_AS_REQUESTED')
    freeze(out/'STAGE_STATUS.json',gates)
    text(out/'PILOT_REPORT.md','# GPU pilot — NOT RUN\n\nThe 20-outcome source-only roster and 80 logical model/framing scores are planned. No RM weights were downloaded, no GPU was started, and no external rewards exist. Offline tokenizer/card-parity checks and tiny random classification fixtures are software tests, not a successful Skywork GPU pilot. Three scoring passes in the future pilot test repeated and batched behavior (240 scalar checks total); the initial canonical 80 cached logical values can be reused for full coverage. GPU repeatability, peak memory, OOM behavior and real score spread remain unverified.\n')
    text(out/'PREFLIGHT.md',f'''# Reward-model outcome scoring preflight v1

**Stop: implementation/preflight only. No live compute, checkpoint download or shared-storage change is authorized.**

Data verification PASS: {audit['source_outcomes']} original + {audit['factorial_outcomes']} factorial = 910 exact logical IDs; no literal duplicates. Source raw parsing preserves 9,510 train /1,000 reserved edges and 190,190/19,999 valid source choices (10/1 invalid slots excluded). Historical five category folds and 203 both-unseen comparisons are copied exactly. The factorial bank retains 400 outcomes,50 families,600 pairs,100 tradeoffs and11,988 valid +12 uncertain attempts. R0/R1/R2 scalar forecast metrics replay with maximum error {audit['max_baseline_metric_error']}; old R1 tradeoff loss remains {audit['original_log_loss']:.10f} and Brier {audit['original_brier']:.10f}.

Both exact Skywork models/tokenizers are SHA-pinned; see `configs/scoring_v1.yaml` and `TOKENIZATION_REPORT.json`. All3,640 model/framing/outcome tokenizations match the cards' BOS-safe reference. No system message, appended generation prompt, model weight, truncation or remote code was used. Qwen's own empty thinking block is preserved. Longest inputs: {canonical({m:r['max_token_count'] for m,r in tok['models'].items()})}; frozen cap512. The two fixed prompts and all20 source-only pilot IDs are sealed before RM scoring or fitting.

The source-only fitter estimates unconstrained beta and order gamma using observed orientation counts, no intercept. It uses the historical inner partitions and refits each original category fold; a full-training beta never masquerades as category-held-out. Every framing is retained. Primary selection uses source-only inner-OOF evidence and falls back to neutral on ambiguity, within each outer training fold. Both directions of beta are reported. Test-label reads require a hash-bound source-fit/forecast seal.

Infrastructure docs/registry pinned at `{INFRA_REF}`. Neither target RM is registered there. Base instruction models are not substitutes. Actual shared pool presence remains NOT CHECKED because no account/mount was supplied. The local isolated Pixi lock covers Linux/CUDA12.8 and macOS; it does not change older inference environments. The runner uses direct Transformers classification, not the lab generation endpoint. GPU-specific compatibility is pending.

Planning GPU cost: two hours on one24GB GPU at public listed rates about$0.54–$1.78, plus disk overhead. The two checkpoint payloads total approximately{storage:.2f}GB; a40GB incremental shared allowance is about$2.80 per30days at the published standard tier, if approved. A conservative two-hour-plus-30-day-storage estimate with20% reserve is about${estimate['liability_at_highest_24gb_rate_with_30day_storage_and20pct_reserve_usd']:.2f}. This is not a quote, throughput measurement, storage authorization or budget. Recheck availability/rate and pilot timings before full scoring; unused shared storage remains billable until maintained.

Required before live work: securely supplied shared RunPod access; an explicit new compute budget/rate/timeout; researcher license/access approval; maintainer-approved pinned registry entries/checkpoint placement; and `pixi run model-list/model-check` plus mounted-path/hash verification. No message or registry change was sent to the maintainer. The proposal and exact run/sync/cleanup commands are in the package handoff. A20-outcome GPU pilot for both models/two framings must pass before the910-outcome run. No ArmoRM, new Luna choices, fine-tuning, token rankings or multivariate RM ensemble is part of v1.

These are exploratory new baselines on an already-exposed bank. Previous aggregate and item-level outcomes are known. Neither success nor failure identifies Luna's internal reward model or preference mechanism. All scientific result files, figures and coefficient signs await real authorized scoring; none is fabricated in this preflight.
''')
    return dict(status='PREFLIGHT_ONLY',source=audit,tokenization=tok,launch=gates['live_launch'],cost_usd=0)
