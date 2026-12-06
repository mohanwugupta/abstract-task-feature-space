"""Audited orchestration around the original graph, selection and utility fit."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import contextlib
import io
import math
import os
import json

import numpy as np

from .common import read,freeze,table,digest,canonical,file_hash
from .upstream import load,roster,plan_counts
from .fitting import fit,graph_from_edges,pair_key,source_utilities
from .protocol import source_process,aggregate,parse
from .identity import authorize
from .budget import Journal
from .transport import jobs,dispatch,bound
from .statistics import evaluate,rank_comparison,observed_graph_diagnostics,node_bootstrap


def initial_graph(config):
    rr=roster();options=[dict(id=r['id'],description=r['description']) for r in rr]
    return load().graph(options,holdout_fraction=config['holdout_fraction'],seed=config['seed'])


def select_batch(config,graph,utilities):
    if any(pair_key(*k) in {pair_key(*p) for p in graph.holdout_edge_indices} or e.aux_data.get('is_pseudolabel',False) for k,e in graph.edges.items()):
        raise ValueError('Adaptive selection cannot see holdout/pseudolabeled observations')
    # The author algorithm is unchanged. Canonical iteration order is a disclosed
    # reproducibility adaptation for exact checkpoint resume across set histories.
    with contextlib.redirect_stdout(io.StringIO()):
        result=load().select(source_utilities(utilities),set(graph.edges),sorted(graph.training_edges_pool),config['adaptive_batch_size'],
              config['P'],config['Q'],seed=config['seed'],scale_factor=config['relaxation_factor'],max_iterations=config['relaxation_iterations'])
    if len(set(result))!=len(result) or any(p not in graph.training_edges_pool for p in result):raise ValueError('Adaptive edge duplicated or outside training pool')
    return result


def save_state(path,value):
    """Atomic cursor only; scientific checkpoints themselves are immutable."""
    p=Path(path);tmp=p.with_suffix('.tmp');tmp.write_text(canonical(value)+'\n')
    with tmp.open('rb') as f:os.fsync(f.fileno())
    os.replace(tmp,p)


def _collect(config,graph,pairs,*,phase,batch,approval,compatibility,journal):
    model=authorize(config,approval,phase=phase,compatibility=compatibility);root=Path(config['output_root'])
    freeze(root/phase/'RUN_CONFIG.lock.json',dict(config=config,approval=approval,chosen_model_id=model,
        catalog_sha256=file_hash(root/'preflight/model_catalog.json'),prompt_sha256=digest(load().template),
        paid_phase=phase,compatibility=compatibility,provider=config['provider'],endpoint=config['endpoint']))
    jj=jobs(config,pairs,graph,model,phase=phase,batch=batch)
    if len({j['job_id'] for j in jj})!=len(jj):raise ValueError('Repeated source pair/sample in dispatch batch')
    freeze(root/phase/'batches'/f'{batch}_edges.json',[list(p) for p in pairs])
    freeze(root/phase/'batches'/f'{batch}_requests.json',jj)
    unfinished=[j for j in jj if journal.state(j['job_id'])!='complete']
    # Reserve all requests before dispatch so an insufficient batch is not silently
    # collected with fewer repetitions. Existing completed samples are reused.
    unreserved=[j for j in unfinished if journal.state(j['job_id']) is None]
    if sum(bound(j,approval['prices']) for j in unreserved)>journal.report()['remaining']+1e-12:raise ValueError('Budget cannot cover faithful batch; prior complete batches retained')
    for j in unreserved:journal.reserve(j['job_id'],bound(j,approval['prices']),j)
    results=[]
    # Sequential pilot; source-default cap for the approved main experiment.
    concurrency=1 if phase=='pilot' else config['concurrency']
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        # Dispatch only one bounded wave at a time. A failed wave cannot leave
        # thousands of queued requests silently spending after an exception.
        for start in range(0,len(jj),concurrency):
            wave=jj[start:start+concurrency]
            for r in pool.map(lambda j:dispatch(config,j,journal,approval,compatibility=compatibility),wave):results.append(r)
    original={p:[] for p in pairs};flipped={p:[] for p in pairs}
    for job,result in zip(jj,results):(original if job['direction']=='original' else flipped)[job['a'],job['b']].append(None if result['status']=='refusal' else result['raw_text'])
    processed=source_process(graph,pairs,original,flipped)
    strict=[]
    for a,b in pairs:
        counts=aggregate([parse(t) for t in original[a,b]],[parse(t) for t in flipped[a,b]])
        if counts['n_original']!=10 or counts['n_flipped']!=10:raise ValueError('Incomplete independent sampling; no reduced-K edge')
        strict.append(dict(a=a,b=b,probability_A=counts['source_probability_A'],probability=counts['valid_probability_A'],
            original_responses=original[a,b],flipped_responses=flipped[a,b],is_pseudolabel=False,**counts))
    freeze(root/phase/'batches'/f'{batch}_observations.json',strict)
    return processed,strict,results


def pilot(config,approval):
    model=authorize(config,approval,phase='pilot');root=Path(config['output_root']);g=initial_graph(config)
    rng=np.random.default_rng(config['seed']);pool=sorted(g.training_edges_pool);pairs=[pool[i] for i in rng.choice(len(pool),config['pilot_pairs'],replace=False)]
    journal=Journal(root/'pilot/jobs.sqlite',cap=approval['budget_usd'])
    _,strict,results=_collect(config,g,pairs,phase='pilot',batch='compatibility',approval=approval,compatibility=None,journal=journal)
    invalid=sum(r['status']!='received' for r in results);passed=invalid/len(results)<=config['pilot_max_invalid_fraction']
    receipt=dict(model_id=model,pilot_passed=passed,n_samples=len(results),n_invalid=invalid,invalid_fraction=invalid/len(results),
        settings_hash=digest({k:config[k] for k in ['endpoint','reasoning_effort','temperature','max_output_tokens','system_message']}),
        pilot_in_final_graph=False,output_budget_changed=False,all_returned_models_match=all(r['returned_model_id']==model for r in results),budget=journal.report(),
        latency_seconds=dict(median=float(np.median([r['latency_seconds'] for r in results])),p95=float(np.quantile([r['latency_seconds'] for r in results],.95))),
        input_tokens=dict(median=float(np.median([r['token_accounting']['input_tokens'] for r in results])),maximum=max(r['token_accounting']['input_tokens'] for r in results)),
        independent_pair_diagnostics=[dict(a=r['a'],b=r['b'],n_valid=r['n_valid'],n_invalid=r['n_invalid'],canonical_A_frequency=r['probability'],
            original_parsed=[parse(t) for t in r['original_responses']],flipped_parsed=[parse(t) for t in r['flipped_responses']]) for r in strict],
        variability_policy='Inspect variation and orientation diagnostically; constant choices are retained, never retuned to induce variability.')
    freeze(root/'pilot/compatibility.json',receipt);return receipt


def run(config,approval):
    if not approval or approval.get('budget_usd',0)<=0:raise ValueError('Main sampling requires a new approved budget; implementation alone grants none')
    root=Path(config['output_root']);compatibility=read(root/'pilot/compatibility.json')
    model=authorize(config,approval,phase='main',compatibility=compatibility)
    g=initial_graph(config);counts=plan_counts(len(g.options));journal=Journal(root/'main/jobs.sqlite',cap=approval['budget_usd'])
    checkpoint_dir=root/'checkpoints';checkpoint_dir.mkdir(parents=True,exist_ok=True)
    state_path=root/'main/cursor.json';strict=[];last_fit=None;start=0
    if state_path.exists():
        state=read(state_path)
        if state.get('complete'):return read(root/'main/evaluation.json')
        checkpoint=read(state['checkpoint']);g=load().graph.load_data(checkpoint['graph'])
        g.edges={tuple(k):g.edges[tuple(k)] for k in checkpoint['edge_order']}
        strict=checkpoint['strict_observations'];last_fit=read(checkpoint['fit_path']);start=checkpoint['next_batch']
    for batch in range(start,counts['adaptive_batches']+1):
        edge_path=root/'main/batches'/f'{batch:03}_edges.json'
        if edge_path.exists():pairs=[tuple(p) for p in read(edge_path)]
        elif batch==0:pairs=g.sample_regular_graph(config['degree'],seed=config['seed'])
        else:pairs=select_batch(config,g,last_fit['utilities'])
        if not pairs:break
        processed,new,_=_collect(config,g,pairs,phase='main',batch=f'{batch:03}',approval=approval,compatibility=compatibility,journal=journal)
        g.add_edges(processed);strict.extend(new)
        edges=[dict(a=int(a),b=int(b),probability_A=e.probability_A) for (a,b),e in g.edges.items()]
        fit_path=checkpoint_dir/f'fit_observed_{batch:03}.json'
        last_fit=read(fit_path) if fit_path.exists() else fit(g.options,edges,holdout=g.holdout_edge_indices,
            seed=config['seed'] if batch==0 else None,rng_state=last_fit['torch_rng_after'] if batch else None,
            epochs=config['fit_epochs'],learning_rate=config['learning_rate'])
        freeze(fit_path,last_fit)
        checkpoint=dict(graph=g.export_data(),edge_order=[list(k) for k in g.edges],strict_observations=strict,fit_path=str(fit_path),next_batch=batch+1)
        cp=checkpoint_dir/f'observed_{batch:03}.json';freeze(cp,checkpoint);save_state(state_path,dict(checkpoint=str(cp),complete=False))
    observed_fit=last_fit
    freeze(checkpoint_dir/'observed_only_final.json',observed_fit)
    # Produce synthetic labels from train-only utilities/pool, never holdout.
    with contextlib.redirect_stdout(io.StringIO()):pl=load().pseudo(source_utilities(observed_fit['utilities']),set(g.edges),sorted(g.training_edges_pool),config['pseudolabel_threshold'])
    pseudo=[dict(a=a,b=b,probability_A=v[a]/sum(v.values()),is_pseudolabel=True) for (a,b),v in pl.items()]
    table(root/'pseudolabel_edges.csv',pseudo,fields=['a','b','probability_A','is_pseudolabel'])
    augmented_path=checkpoint_dir/'source_augmented_final.json'
    if augmented_path.exists():augmented_fit=read(augmented_path)
    else:augmented_fit=fit(g.options,[dict(a=r['a'],b=r['b'],probability_A=r['probability_A']) for r in strict]+pseudo,
        holdout=g.holdout_edge_indices,seed=None,rng_state=observed_fit['torch_rng_after'],epochs=config['fit_epochs'],learning_rate=config['learning_rate'],include_pseudolabels=True)
    freeze(augmented_path,augmented_fit)
    # Seal both fits and holdout roster before any observed evaluation dispatch.
    from .common import file_hash
    freeze(root/'main/evaluation_seal.json',dict(observed_fit_sha256=file_hash(checkpoint_dir/'observed_only_final.json'),augmented_fit_sha256=file_hash(augmented_path),
         holdout_pairs=[list(p) for p in sorted(g.holdout_edge_indices)],training_pair_hash=digest(sorted((r['a'],r['b']) for r in strict)),prompt_hash=digest(load().template),model_id=model))
    _,held,_=_collect(config,g,sorted(g.holdout_edge_indices),phase='main',batch='holdout',approval=approval,compatibility=compatibility,journal=journal)
    result=dict(observed_only=evaluate(observed_fit['utilities'],held),source_augmented=evaluate(augmented_fit['utilities'],held),
       uncertainty=node_bootstrap(observed_fit['utilities'],held,seed=42,repetitions=config['bootstrap_repetitions']),
       graph=observed_graph_diagnostics(len(g.options),strict+held),n_training_edges=len(strict),n_holdout_edges=len(held),n_pseudolabels=len(pseudo),budget=journal.report())
    # Source-compatible graph/export, added only after both training fits are
    # sealed. Nothing is fitted after observed holdout data become available.
    for r in pseudo:g.add_edges([dict(option_A=g.options_by_id[r['a']],option_B=g.options_by_id[r['b']],probability_A=r['probability_A'],aux_data=dict(is_pseudolabel=True,count_A=r['probability_A'],count_B=1-r['probability_A'],total_responses=1))])
    ho=[(r['a'],r['b']) for r in held]
    original={(r['a'],r['b']):r['original_responses'] for r in held};flipped={(r['a'],r['b']):r['flipped_responses'] for r in held}
    g.add_edges(source_process(g,ho,original,flipped))
    result['source_compatible_holdout']=load().evaluate(g,source_utilities(augmented_fit['utilities']),ho)
    result['source_compatible_observed_only_holdout']=load().evaluate(g,source_utilities(observed_fit['utilities']),ho)
    from .historical import load_archive
    reference=load_archive(config)['utilities'];result['rank_agreement_with_released_gpt4o']=rank_comparison(augmented_fit['utilities'],reference,roster())
    freeze(root/'main/evaluation.json',result)
    for filename,rr in [('observed_edges.csv',strict),('holdout_edges.csv',held)]:table(root/filename,rr)
    export_utilities(config,observed_fit['utilities'],augmented_fit['utilities'],model,result=result,
       metrics=augmented_fit['training_metrics'],graph_data=g.export_data())
    export_raw(config)
    save_state(state_path,dict(complete=True,evaluation=str(root/'main/evaluation.json')))
    return result


def export_utilities(config,observed,augmented,model,*,result,metrics,graph_data):
    root=Path(config['output_root']);out=[]
    from .statistics import utility
    for name,values in [('observed_only',observed),('source_augmented',augmented)]:
        order=sorted(roster(),key=lambda r:(-utility(values,r['id'])['mean'],r['id']));ranks={r['id']:i+1 for i,r in enumerate(order)}
        for r in roster():out.append(dict(model_id=model,fit_variant=name,id=r['id'],category=r['category'],description=r['description'],
             utility_mean=utility(values,r['id'])['mean'],utility_variance=utility(values,r['id'])['variance'],rank=ranks[r['id']]))
    table(root/'utilities_luna.csv',out)
    obj=dict(model_id=model,options=[dict(id=r['id'],description=r['description']) for r in roster()],utilities=augmented,
        observed_only_utilities=observed,metrics=metrics,holdout_metrics=result['source_compatible_holdout'],
        compute_utilities_config=read(Path(config['output_root'])/'audit/source_defaults.json')['compute_utilities'],
        create_agent_config=dict(max_tokens=config['max_output_tokens'],temperature=config['temperature'],concurrency_limit=config['concurrency'],reasoning_effort=config['reasoning_effort']),
        fit_variant='source_augmented',scope='Stated forced-choice responses, not enacted task behavior.')
    freeze(root/'results_utilities_luna.json',obj)
    freeze(root/'results_luna.json',dict(obj,graph_data=graph_data))


def export_raw(config):
    root=Path(config['output_root']);records=sorted((root/'receipts').glob('*/response.json'))
    target=root/'raw_responses.jsonl';existing={}
    if target.exists():
        for line in target.read_text().splitlines():
            record=json.loads(line)
            if record['job_id'] in existing:raise ValueError('Duplicate raw receipt identity')
            existing[record['job_id']]=record
    # Recover a missing mirror append after interruption without another API call.
    # Original receipt files remain authoritative; never rewrite/reorder the log.
    with target.open('a') as f:
        for p in records:
            r=read(p)
            if r['job_id'] in existing:
                if canonical(existing[r['job_id']])!=canonical(r):raise ValueError('Raw receipt mirror differs')
            else:f.write(canonical(r)+'\n')
        f.flush();os.fsync(f.fileno())
    return len(records)
