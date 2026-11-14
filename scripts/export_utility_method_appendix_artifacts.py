"""Export audit views from immutable receipts; no target access or API calls."""
from collections import defaultdict,Counter
import csv
import json
from pathlib import Path

from feature_space_pilot.io import file_hash
from feature_space_pilot.utility_validation.method_appendix.core import read,table,pooling_weights,SUPPORT
from feature_space_pilot.utility_validation.method_appendix import semantic
from feature_space_pilot.utility_validation.method_appendix.live import Book


def main():
    c=read('configs/utility_method_appendix_v2.json');out=Path(c['output_root']);split=read(out/'audit/split.json');records=semantic.loaded_records(c);arm=read(out/'elicitation/selected_protocol.json')['selected']
    rating={}
    for scope in ('screen','development','validation'):
        p=out/'semantic_review'/f'{scope}_ratings.json'
        if p.exists(): rating.update(read(p))
    annotated=[];weights=[];quality=[]
    for scope,ids in [('D60',split['development']),('V120',split['validation'])]:
        for oid in ids:
            if oid not in rating: continue
            for a in sorted(set(['C8x2',arm])):
                row,_,ann=semantic.arm_measures(records,oid,a,rating[oid]);quality.append(dict(cohort=scope,**row))
                annotated += [dict(cohort=scope,outcome_id=oid,arm=a,**r) for r in ann]
                for mode in ('ordinary','reliability','grounded','combined'):
                    for f,w in zip(ann,pooling_weights(ann,mode)):
                        weights.append(dict(cohort=scope,outcome_id=oid,arm=a,pooling=mode,feature_id=f['feature_id'],independent_run=f['run'],cluster=f['cluster'],support=f['support'],weight=float(w),outcome_balanced_fitting_weight=1/len(ann)))
    table(out/'semantic_review/all_annotated_features.csv',annotated)
    table(out/'representation/all_sentence_contributions.csv',weights)
    table(out/'audit/all_outcome_semantic_measures.csv',quality)
    outcomes={r['outcome_id']:r for r in read(out/'audit/outcomes.json')}
    for scope in ('development','validation'):
        p=out/'representation'/f'{scope}_corpus.json'
        if not p.exists():continue
        corpus=read(p);flags=[]
        for a in corpus['assignments']:
            rr=a['annotations'];flags.append(dict(outcome_id=a['outcome_id'],source=a['source'],n_sentences=len(a['indices']),all_zero_grounded_fallback=bool(rr) and all(SUPPORT[r['support']]==0 for r in rr),original_text_fallback=any(corpus['rows'][j]['id'].startswith('fallback_') for j in a['indices']),independent_runs=len({r['run'] for r in rr})))
        table(out/'representation'/f'{scope}_pooling_flags.csv',flags)
    # New ledger costs are separate from historical receipt-ticket joins.
    book=Book(out,150,c['stage_caps']);state=book._state();usage=defaultdict(lambda:defaultdict(int));charges=defaultdict(int)
    for line in book.path.read_text().splitlines():
        e=json.loads(line)
        if e['event']=='charge':
            u=e['usage'];j=e['job_id'];charges[j]+=1
            for k in ('input_tokens','output_tokens'):usage[j][k]+=u[k]
            usage[j]['reasoning_tokens']+=u['output_tokens_details']['reasoning_tokens']
            usage[j]['cached_tokens']+=u['input_tokens_details']['cached_tokens'];usage[j]['cache_write_tokens']+=u['input_tokens_details']['cache_write_tokens']
    budget=[]
    for jid,r in state.items():
        p=out/'elicitation/receipts'/jid/'request.json';j=read(p) if p.exists() else None
        budget.append(dict(job_id=jid,stage=r['stage'],reserved_bound_usd=r['bound'],settled_usd=r['cost'],remaining_liability_usd=0 if r['closed'] else max(0,r['bound']-r['cost']),closed=r['closed'],charged_attempts=charges[jid],outcome_id=j['outcome_id'] if j else None,variant=j['variant'] if j else None,model=j['payload']['model'] if j else None,**{k:usage[jid][k] for k in ['input_tokens','output_tokens','reasoning_tokens','cached_tokens','cache_write_tokens']}))
    table(out/'budget/ledger.csv',budget)
    stage=[]
    for name,cap in c['stage_caps'].items():
        rr=[r for r in budget if r['stage']==name]
        stage.append(dict(stage=name,cap_usd=cap,n_reserved_jobs=len(rr),charged_attempts=sum(r['charged_attempts'] for r in rr),settled_usd=sum(r['settled_usd'] for r in rr),remaining_liability_usd=sum(r['remaining_liability_usd'] for r in rr),input_tokens=sum(r['input_tokens'] for r in rr),output_tokens=sum(r['output_tokens'] for r in rr),reasoning_tokens=sum(r['reasoning_tokens'] for r in rr)))
    table(out/'budget/stage_costs.csv',stage)
    (out/'budget/accounting_summary.json').write_text(json.dumps(dict(book.report(),charged_calls=sum(charges.values()),token_totals={k:sum(v[k] for v in usage.values()) for k in ('input_tokens','output_tokens','reasoning_tokens','cached_tokens','cache_write_tokens')},historical_ledger_changes=False,local_embedding_api_cost_usd=0),sort_keys=True,indent=2)+'\n')
    summary=[]
    for cohort in ('D60','V120'):
        for a in sorted(set(['C8x2',arm])):
            rr=[r for r in quality if r['cohort']==cohort and r['arm']==a]
            if rr: summary.append(dict(cohort=cohort,arm=a,n_outcomes=len(rr),**{k:sum(r[k] for r in rr)/len(rr) for k in ('n_features','grounded_yield','nonparaphrase_yield','unsupported_fraction','semantic_jaccard','type_coverage')},interpretation='Descriptive frozen-protocol measurement; AI-assisted; no utility-based selection'))
    table(out/'audit/semantic_quality_summary.csv',summary)
    index='''# Reproducibility index

All paths below are relative to this versioned root. The paper's existing GPT-4o utility means are used; no new preference data are collected.

| Evidence | Source |
| --- | --- |
| Frozen S24 / V120 IDs, categories, shortages and dependency rules | `audit/split.json` |
| Historical sources and preservation hashes | `audit/preservation.json`, `verification/replay_*.json` |
| Source history / prior synthetic exclusion | `audit/registration.json`, `audit/prior_generation_exposure_check.json` |
| One-time target access and sealed methods | `audit/method_freeze.json`, `audit/prediction_seal.json`, `audit/target_access.jsonl` |
| All native API requests, raw responses and rejected attempts | `elicitation/receipts/` |
| Utility-free semantic selection | `elicitation/selected_protocol.json`, `semantic_review/arm_measures.csv` |
| Full blind ratings, matched properties, reasons, evidence and signatures | `semantic_review/all_annotated_features.csv`, `semantic_review/*_ratings.json` |
| Random audit sample, critical cases, reviewer disagreements | `semantic_review/*_audit_sample.json`, `semantic_review/reviewer_disagreement_*.csv` |
| Strict/looser matching sensitivity | `semantic_review/*_matching_sensitivity.csv` |
| Independent-run pooling / exact sentence contributions | `representation/all_sentence_contributions.csv`, `representation/*_pooling_flags.csv` |
| Native feature versus exact matched prose token/segment counts | `representation/*_prose_segments.json`, `elicitation/*_prose_jobs.json` |
| All D60 model alternatives, nested fits and 99 full-selection nulls | `representation/development_models/`, `representation/development_metrics.csv`, `representation/development_paired_intervals.csv` |
| D60 candidate / baseline fallback | `representation/selected_candidate.json`, `audit/control_alignment_amendment.json` |
| Final D60-only fitted models and sealed predictions | `validation/final_models/`, `validation/sealed_predictions.json` |
| One-time V120 metrics, residuals, intervals, contrasts | `validation/scores.json`, `validation/outcome_predictions.csv` |
| Observed-only graph and complete triads | `validation/behavior.json`, `validation/observed_edges.csv`, `validation/observed_triads.csv` |
| Actual stage/token/reasoning costs and pending liabilities | `budget/ledger.jsonl`, `budget/ledger.csv`, `budget/stage_costs.csv`, `budget/accounting_summary.json` |
| Original D60 production costs, kept separate | `budget/native_historical_settled_costs_v2.json`, `semantic_review/yield_per_settled_generation_cost.csv` |
| Exact prices and free counting endpoint evidence | `budget/price_capability_evidence.json`, `budget/input_count_endpoint_evidence.json` |
| RED/GREEN and complete test receipts | `verification/tdd_history.json`, `verification/tdd_history_final.json`, `verification/final_full_suite.xml` |
| Local model/dependency provenance | `representation/*_embedding_seal.json`, `representation/*_*.manifest.json`, `verification/*_dependencies.json` |

The original complete sentence/PC explorer remains at `artifacts/utility_embedding_pca/feature_embedding_pca_v1/semantic/c465698c94489e189bec/mpnet/PC_INTERPRETATION_REPORT.html`. It is descriptive and never the prospective prediction basis.

Export this index, annotated features, contribution tables and ledger CSVs with `PYTHONPATH=. .venv/bin/python scripts/export_utility_method_appendix_artifacts.py`. This script reads saved receipts only and never accesses released target values, credentials or an API. Rebuild the appendix with the module's `appendix` command, then its presentation renderer. Numerical replay never unseals targets again.
'''
    (out/'appendix/REPRODUCIBILITY_INDEX.md').write_text(index)
    print(json.dumps(dict(annotated_feature_rows=len(annotated),contribution_rows=len(weights),accounting=book.report())))


if __name__=='__main__':main()
