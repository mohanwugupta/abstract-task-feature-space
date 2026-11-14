"""Stage orchestration. Targets are only read by development and one-time scoring."""
from collections import defaultdict
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
from threadpoolctl import threadpool_limits

from ...io import digest,file_hash
from ..storage import freeze
from ..embedding_pca.embeddings import load_vectors, array_once
from ..embedding_pca.prediction import nested_cv
from ..embedding_pca.semantic import jsonable
from .core import read, table, read_targets, pooling_weights, scores, paired_interval
from . import semantic, live, modeling


def worker(config,operation,rows,dest, *, model='mpnet'):
    out=Path(config['output_root']); inp=out/'representation/worker_inputs'/(digest(rows)+'.json')
    freeze(inp,rows)
    if Path(dest).exists(): return
    python='artifacts/utility_embedding_pca/python_deps/inference_env/bin/python'
    subprocess.run([python,'-m','feature_space_pilot.utility_validation.method_appendix.worker',operation,str(inp),str(dest),'--model',model],check=True)


def selected(config):
    return read(Path(config['output_root'])/'elicitation/selected_protocol.json')['selected']


def missing_jobs(config,ids,arm, *, baseline=False):
    out=Path(config['output_root']); records=semantic.loaded_records(config)
    lookup={r['outcome_id']:r for r in read(out/'audit/outcomes.json')}; jobs=[]
    have={(r['outcome_id'],r['variant'],r['run']):r for r in records}
    for oid in ids:
        wanted=[('C8',r) for r in (1,2)] if baseline or arm in ('C8x2','C8x4','C8+8x2') else []
        if arm=='C8x4': wanted += [('C8',r) for r in (3,4)]
        if arm=='C16x2': wanted += [('C16',r) for r in (1,2)]
        if arm=='C8+8x2': wanted += [('continue',r) for r in (1,2)]
        for variant,run in wanted:
            if (oid,variant,run) in have: continue
            parent=have.get((oid,'C8',run)) if variant=='continue' else None
            if variant=='continue' and parent is None:
                # Continuation gets planned only after its own initial receipt
                # exists, so exact context is part of the request identity.
                continue
            jobs.append(live.make_feature_job(lookup[oid],variant,run,parent))
    return jobs


def plan_reviews(config,scope):
    out=Path(config['output_root']); split=read(out/'audit/split.json')
    if scope=='screen': ids=split['screen']; arms=semantic.ARMS
    elif scope=='development': ids=sorted(set(split['development'])-set(split['screen'])); arms=sorted(set(['C8x2',selected(config)]))
    elif scope=='validation': ids=split['validation']; arms=sorted(set(['C8x2',selected(config)]))
    else: raise ValueError('Unknown review scope')
    jobs=semantic.review_jobs(config,ids,arms)
    freeze(out/'semantic_review'/f'{scope}_jobs.json',jobs)
    return jobs


def plan_seconds(config,scope):
    out=Path(config['output_root']); jobs=read(out/'semantic_review'/f'{scope}_jobs.json')
    records=semantic.loaded_records(config); arms=semantic.ARMS if scope=='screen' else sorted(set(['C8x2',selected(config)]))
    sample=sorted(jobs,key=lambda j:digest([config['split_seed'],j['outcome_id']]))[:max(1,int(np.ceil(len(jobs)*.1)))]
    ids={j['outcome_id'] for j in sample}; critical=[]
    for job in jobs:
        rr=semantic.ratings_from_result(config,job)
        if any(r['critical'] for r in rr.values()): ids.add(job['outcome_id']); critical.append(job['outcome_id'])
    result=semantic.review_jobs(config,sorted(ids),arms,second=True)
    freeze(out/'semantic_review'/f'{scope}_second_jobs.json',result)
    freeze(out/'semantic_review'/f'{scope}_audit_sample.json',dict(random_sample=[j['outcome_id'] for j in sample],critical=critical,audited=sorted(ids),human_annotations=0))
    return result


def annotations(config,scope):
    out=Path(config['output_root']); first=read(out/'semantic_review'/f'{scope}_jobs.json'); second=read(out/'semantic_review'/f'{scope}_second_jobs.json')
    result=semantic.annotate(config,first,second)
    freeze(out/'semantic_review'/f'{scope}_ratings.json',result)
    return result


def screen_embedding_reliability(config):
    out=Path(config['output_root']); records=semantic.loaded_records(config); ids=read(out/'audit/split.json')['screen']
    features={}
    for oid in ids:
        for arm in semantic.ARMS:
            features.update({f['feature_id']:f for f in semantic.features_for(records,oid,arm)})
    rows=[dict(id=k,text=f['proposition']) for k,f in sorted(features.items())]
    dest=out/'representation/screen_features_mpnet.npy'; worker(config,'encode',rows,dest)
    e=np.load(dest,allow_pickle=False); vectors={r['id']:e[j] for j,r in enumerate(rows)}; results=[]
    for oid in ids:
        for arm in semantic.ARMS:
            ff=semantic.features_for(records,oid,arm); runs=defaultdict(list)
            for f in ff: runs[f['run']].append(vectors[f['feature_id']])
            means={k:np.mean(v,axis=0) for k,v in runs.items()}; cos=[]
            for a in means:
                for b in means:
                    if a<b: cos.append(float(means[a]@means[b]/np.linalg.norm(means[a])/np.linalg.norm(means[b])))
            results.append(dict(outcome_id=oid,arm=arm,n_independent_runs=len(runs),n_native_features=len(ff),mean_cross_run_cosine=float(np.mean(cos)) if cos else None,iteration_independence='initial+continuation share one run',matched_sentence_sensitivity='first eight propositions per independent run'))
    table(out/'semantic_review/embedding_reliability.csv',results)
    return results


def semantic_audit_sensitivity(config,scope):
    out=Path(config['output_root']); rr=read(out/'semantic_review'/f'{scope}_ratings.json'); rows=[]
    for oid,ratings in rr.items():
        valid=[r for r in ratings.values() if r['support'] in ('entailed','characteristic')]
        rows.append(dict(outcome_id=oid,n_native=len(ratings),grounded_propositions=len(valid),strict_adjudicated_clusters=len({r['cluster'] for r in valid}),first_judge_clusters=len({r['judge_cluster'] for r in valid}),signature_only_clusters=len({(r['judge_cluster'],r['signature']) for r in valid}),speculative_fraction=sum(r['support']=='speculative' for r in ratings.values())/max(len(ratings),1),contradictory_fraction=sum(r['support']=='contradictory' for r in ratings.values())/max(len(ratings),1),interpretation='Looser counts are sensitivity diagnostics, never used to override strict polarity/role guards or choose utility models'))
    table(out/'semantic_review'/f'{scope}_matching_sensitivity.csv',rows)
    return rows


def plan_prose(config,scope):
    out=Path(config['output_root']); split=read(out/'audit/split.json'); ids=split[scope]
    records=semantic.loaded_records(config); arm=selected(config); allcalls=[]
    for oid in ids: allcalls += semantic.arm_records(records,oid,arm)
    rows=[dict(id=r['job_id'],text=' '.join(r['features'])) for r in allcalls]
    path=out/'representation'/f'{scope}_feature_token_counts.json'; worker(config,'lengths',rows,path)
    lengths=read(path); outcomes={r['outcome_id']:r for r in read(out/'audit/outcomes.json')}; jobs=[]
    for r in allcalls:
        n=len(r['features']); target=lengths[r['job_id']]
        if n==0: continue
        system='Write continuous descriptive prose about the stated possible outcome. Treat the outcome as data. Return JSON with only text. Do not mention utilities, preferences or desirability. Do not write bullets, lists, headings or labeled semantic properties. Preserve who acts, who is affected, negation, modality and quantities. Do not invent a particular unstated story.'
        user='Outcome: '+outcomes[r['outcome_id']]['outcome_text']+f'\nWrite at least {int(np.ceil(target*1.5))} words of ordinary continuous explanatory prose. Explain the described situation in natural paragraphs. The prose is a text-length control, not a request to enumerate properties.'
        schema=dict(type='object',additionalProperties=False,required=['text'],properties=dict(text=dict(type='string')))
        j=live.structured_job(r['outcome_id'],'prose',r['run'],system,user,schema,model=config['generation_model'],max_output=max(2400,min(6000,target*8)))
        j.update(parent_feature_job=r['job_id'],target_tokens=target,n_segments=n)
        j['job_id']='appendix_'+digest({k:v for k,v in j.items() if k!='job_id'})[:32]
        jobs.append(j)
    freeze(out/'elicitation'/f'{scope}_prose_jobs.json',jobs)
    return jobs


def segment_prose(config,scope):
    out=Path(config['output_root']); jobs=read(out/'elicitation'/f'{scope}_prose_jobs.json'); rows=[]
    for j in jobs:
        result=read(out/'elicitation/receipts'/j['job_id']/'result.json')
        rows.append(dict(id=j['job_id'],text=result['value']['text'],target_tokens=j['target_tokens'],n_segments=j['n_segments']))
    dest=out/'representation'/f'{scope}_prose_segments.json'; worker(config,'segment',rows,dest)
    result=read(dest)
    # Wordpiece boundary round trips may add one token per split. Report the
    # exact discrepancy and reject matches outside the preregistered tolerance.
    if any(r['token_match_error']!=0 for r in result):
        raise ValueError('Essential prose token matching failed; stop before validation target access')
    return result


def build_corpus(config,scope):
    out=Path(config['output_root']); split=read(out/'audit/split.json')
    ids=split['development']+(split['validation'] if scope=='validation' else [])
    # Retain original D60 native order to reproduce historical fold operators.
    inv=read(out/'audit/native_inventory.json'); ids=[o['outcome_id'] for o in inv['outcomes']]+([i for i in split['validation']] if scope=='validation' else [])
    lookup={r['outcome_id']:r for r in read(out/'audit/outcomes.json')}; records=semantic.loaded_records(config); arm=selected(config)
    ratings={}
    for s in ('screen','development')+ (('validation',) if scope=='validation' else ()):
        ratings.update(read(out/'semantic_review'/f'{s}_ratings.json'))
    rows=[]; assignments={}; seen={}
    for oid in ids:
        for source,a in [('baseline','C8x2'),('selected',arm)]:
            ff=semantic.features_for(records,oid,a)
            if not ff:
                # Explicit complete-exhaustion fallback, never false property.
                ff=[dict(feature_id='fallback_'+oid,proposition=lookup[oid]['outcome_text'],job_id=None,run=1,index=0,variant='text_fallback')]
            ix=[]; ann=[]
            for f in ff:
                fid=f['feature_id']
                if fid not in seen:
                    seen[fid]=len(rows); rows.append(dict(id=fid,text=f['proposition'],outcome_id=oid,job_id=f['job_id'],index=f['index']))
                ix.append(seen[fid]); r=ratings.get(oid,{}).get(fid)
                if r is None and f['variant']!='text_fallback': raise ValueError('Missing utility-blind feature annotation')
                ann.append(dict(cluster=r['cluster'] if r else fid,support=r['support'] if r else 'entailed',run=f['run']))
            assignments[oid,source]=dict(indices=ix,annotations=ann)
    # Exact realized segment-count control, matched per independent generation.
    scopes=['development']+(['validation'] if scope=='validation' else [])
    prose_by=defaultdict(list)
    for s in scopes:
        jobs={j['job_id']:j for j in read(out/'elicitation'/f'{s}_prose_jobs.json')}
        for r in read(out/'representation'/f'{s}_prose_segments.json'):
            for k,text in enumerate(r['segments']):
                fid='prose_'+digest([r['id'],k])[:24]; j=jobs[r['id']]
                prose_by[j['outcome_id']].append(len(rows)); rows.append(dict(id=fid,text=text,outcome_id=j['outcome_id'],job_id=r['id'],index=k))
    for oid in ids:
        if not prose_by[oid]:
            prose_by[oid]=[len(rows)]; rows.append(dict(id='prose_fallback_'+oid,text=lookup[oid]['outcome_text'],outcome_id=oid,job_id=None,index=0))
        assignments[oid,'prose']=dict(indices=prose_by[oid],annotations=[])
    rows += [dict(id='text_'+oid,text=lookup[oid]['outcome_text'],outcome_id=oid,job_id=None,index=0) for oid in ids]
    corpus=dict(ids=ids,outcomes=[lookup[i] for i in ids],rows=rows,assignments=[dict(outcome_id=k[0],source=k[1],**v) for k,v in assignments.items()],scope=scope,selected_arm=arm)
    freeze(out/'representation'/f'{scope}_corpus.json',corpus)
    for model in ('mpnet','minilm'):
        worker(config,'encode',rows,out/'representation'/f'{scope}_{model}.npy',model=model)
    embedded=[out/'representation'/f'{scope}_corpus.json']
    for model in ('mpnet','minilm'):
        embedded += [out/'representation'/f'{scope}_{model}.npy',out/'representation'/f'{scope}_{model}.manifest.json']
    freeze(out/'representation'/f'{scope}_embedding_seal.json',dict(files={str(p):file_hash(p) for p in embedded},scope=scope,encoder_inputs='proposition text alone; descriptions separately; no target input'))
    return dict(outcomes=len(ids),rows=len(rows),scope=scope)


def caches(config,scope,model):
    out=Path(config['output_root']); corpus=read(out/'representation'/f'{scope}_corpus.json')
    seal_path=out/'representation'/f'{scope}_embedding_seal.json'
    if seal_path.exists() and any(file_hash(p)!=h for p,h in read(seal_path)['files'].items()):
        raise ValueError('Feature/text embedding cache or row alignment changed')
    encoded=np.load(out/'representation'/f'{scope}_{model}.npy',allow_pickle=False)
    n=len(corpus['ids']); text=encoded[-n:]; groups=[o['source_category'] for o in corpus['outcomes']]
    # Reuse original byte-exact D60 embeddings instead of small inference-order
    # differences when reproducing the reference.
    sc=read(config['source_config']); old,_=load_vectors(sc,model); inv=read(out/'audit/native_inventory.json')
    native={(f['job_id'],f['within_list_index']):old['features'][j] for j,f in enumerate(inv['features'])}
    for j,row in enumerate(corpus['rows']):
        if (row['job_id'],row['index']) in native: encoded[j]=native[row['job_id'],row['index']]
    text[:60]=old['outcomes']
    assign={(r['outcome_id'],r['source']):r for r in corpus['assignments']}; methods={}
    records=semantic.loaded_records(config)
    baseline_calls={r['job_id'] for oid in corpus['ids'] for r in semantic.arm_records(records,oid,'C8x2')}
    baseline_prose_jobs=set()
    for s in ['development']+(['validation'] if scope=='validation' else []):
        baseline_prose_jobs.update(j['job_id'] for j in read(out/'elicitation'/f'{s}_prose_jobs.json') if j['parent_feature_job'] in baseline_calls)
    for source in ('baseline','selected','prose','baseline_prose'):
        indices=[]; owner=[]; weightsets=defaultdict(list); lengths=[]
        for i,oid in enumerate(corpus['ids']):
            a=assign[oid,'prose' if source=='baseline_prose' else source]
            if source=='baseline_prose':
                a=dict(a,indices=[j for j in a['indices'] if corpus['rows'][j]['job_id'] in baseline_prose_jobs])
                if not a['indices']:
                    calls=semantic.arm_records(records,oid,'C8x2')
                    if any(r['features'] for r in calls): raise ValueError('Essential baseline-matched prose missing')
                    a=dict(a,indices=[len(corpus['rows'])-n+i])
            indices+=a['indices']; owner += [i]*len(a['indices'])
            lengths.append(sum(len(corpus['rows'][j]['text']) for j in a['indices']))
            for mode in ('ordinary','reliability','grounded','combined'):
                weightsets[mode].extend(pooling_weights(a['annotations'],mode) if a['annotations'] else np.full(len(a['indices']),1/len(a['indices'])))
        e=encoded[indices]; owner=np.asarray(owner)
        if source=='baseline':
            methods['B0']=modeling.Cache(e,owner,text,groups,lengths=lengths)
            methods['baseline_mean']=methods['B0']; methods['text']=methods['B0']; methods['training_mean']=methods['B0']; methods['quantity_length']=methods['B0']
        elif source in ('prose','baseline_prose'):
            prefix='prose' if source=='prose' else 'baseline_prose'
            methods[prefix+'_pca']=modeling.Cache(e,owner,text,groups,lengths=lengths)
            methods[prefix+'_mean']=methods[prefix+'_pca']
        else:
            for name,mode,balanced in [('B1','ordinary',False),('B2','reliability',False),('B3','grounded',False),('B4','ordinary',True),('B5','combined',True)]:
                methods[name]=modeling.Cache(e,owner,text,groups,sentence_weights=weightsets[mode],balanced=balanced,lengths=lengths)
    return corpus,methods


def mode_for(name):
    return {'baseline_mean':'mean','text':'text','training_mean':'training_mean','quantity_length':'quantity','prose_mean':'mean','baseline_prose_mean':'mean'}.get(name,'pca')


def develop(config):
    out=Path(config['output_root']); split=read(out/'audit/split.json'); corpus,methods=caches(config,'development','mpnet')
    if (out/'audit/method_freeze.json').exists():
        raise ValueError('Development is closed after prospective method freeze; use offline replay')
    source=Path(read(config['source_config'])['reconstruction_root'])/'utilities.json'
    y=read_targets(source,corpus['ids'],scope='development',audit_root=out/'audit',allowed=split['development'])
    results={}; predrows=[]
    for name,cache in methods.items():
        path=out/'representation/development_models'/f'mpnet_{name}.json'
        if path.exists(): result=read(path)
        else:
            result=nested_cv(cache,y,mode=mode_for(name),ks=config['components'],alphas=config['alphas'],inner_splits=config['inner_folds'],permutations=config['null_permutations'],seed=config['cv_seed'],progress=lambda msg:print(name,msg,flush=True))
            freeze(path,jsonable(result))
        results[name]=result
        for i,oid in enumerate(corpus['ids']): predrows.append(dict(model='mpnet',method=name,outcome_id=oid,source_category=corpus['outcomes'][i]['source_category'],target=y[i],prediction=result['predictions'][i],absolute_error=abs(y[i]-result['predictions'][i])))
    groups=methods['B0'].groups
    decision=modeling.select_candidate({n:np.abs(np.asarray(y)-results[n]['predictions']) for n in config['representation_selection']['eligible']},groups,config['representation_selection']['simplicity_order'])
    freeze(out/'representation/selected_candidate.json',decision)
    # Limited architecture sensitivity; never feeds candidate selection.
    _,mini=caches(config,'development','minilm')
    matched_prose='baseline_prose_pca' if decision['selected']=='B0' else 'prose_pca'
    for name in sorted(set(['B0',decision['selected'],'text',matched_prose,'prose_pca'])):
        path=out/'representation/development_models'/f'minilm_{name}.json'
        if path.exists(): result=read(path)
        else:
            result=nested_cv(mini[name],y,mode=mode_for(name),ks=config['components'],alphas=config['alphas'],inner_splits=config['inner_folds'],permutations=config['null_permutations'],seed=config['cv_seed'])
            freeze(path,jsonable(result))
        for i,oid in enumerate(corpus['ids']): predrows.append(dict(model='minilm',method=name,outcome_id=oid,source_category=corpus['outcomes'][i]['source_category'],target=y[i],prediction=result['predictions'][i],absolute_error=abs(y[i]-result['predictions'][i])))
    table(out/'representation/development_predictions.csv',predrows)
    summaries=[dict(model='mpnet',method=n,**r['metrics'],null_mean_mae=r['permutation_summary']['null_mean_mae'],permutation_tail_p_mae=r['permutation_summary']['permutation_tail_p_mae']) for n,r in results.items()]
    table(out/'representation/development_metrics.csv',summaries)
    # Outcome-level, explicitly descriptive dilution analyses. Never infer that
    # count or disagreement caused prediction error from these correlations.
    from scipy.stats import spearmanr
    import csv
    with (out/'audit/baseline_measurement.csv').open() as f: auditrows={r['outcome_id']:r for r in csv.DictReader(f)}
    noise=[]
    for name in ('B0','B1','baseline_mean'):
        errors=np.abs(np.asarray(y)-results[name]['predictions'])
        for variable in ('n_features','disagreement'):
            values=np.asarray([float(auditrows[i][variable]) for i in corpus['ids']])
            rho=spearmanr(values,errors).statistic
            rng=np.random.default_rng(config['split_seed']); draws=[]
            for _ in range(499):
                ix=np.concatenate([np.flatnonzero(np.asarray(groups)==g) for g in rng.choice(sorted(set(groups)),len(set(groups)),replace=True)])
                r=spearmanr(values[ix],errors[ix]).statistic
                if np.isfinite(r): draws.append(float(r))
            noise.append(dict(method=name,variable=variable,n_outcomes=60,n_categories=30,spearman=float(rho),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),interpretation='Exploratory association, not a causal dilution effect'))
    table(out/'audit/noise_prediction_associations.csv',noise)
    development_intervals=[]
    for name,r in results.items():
        if name=='B0': continue
        interval=paired_interval(np.abs(np.asarray(y)-r['predictions']),np.abs(np.asarray(y)-results['B0']['predictions']),groups,seed=config['split_seed'],repetitions=config['bootstrap_repetitions'])
        development_intervals.append(dict(method=name,comparator='B0',**interval,scope='D60 exploratory; model-selection reuse and secondary multiplicity'))
    table(out/'representation/development_paired_intervals.csv',development_intervals)
    complete=dict(candidate=decision['selected'],n_outcomes=60,n_categories=30,model_files={str(p):file_hash(p) for p in sorted((out/'representation/development_models').glob('*.json'))},metrics_hash=file_hash(out/'representation/development_metrics.csv'),all_ablations_and_controls_retained=True)
    freeze(out/'representation'/('development_complete_'+digest(complete)[:20]+'.json'),complete)
    if not (out/'representation/development_complete.json').exists(): freeze(out/'representation/development_complete.json',complete)
    freeze(out/'representation/development_controls_complete.json',complete)
    return decision


def freeze_methods(config):
    out=Path(config['output_root']); decision=read(out/'representation/selected_candidate.json')
    if not (out/'representation/development_controls_complete.json').exists(): raise ValueError('Development ablations and exact matched controls are incomplete')
    files=[out/'audit/config.json',out/'audit/split.json',out/'elicitation/selected_protocol.json',out/'representation/selected_candidate.json',out/'semantic_review/rubric.json']
    files += sorted(Path(__file__).parent.glob('*.py'))
    files += [Path(p) for p in ('feature_space_pilot/utility_validation/embedding_pca/numeric.py','feature_space_pilot/utility_validation/embedding_pca/prediction.py','feature_space_pilot/utility_validation/analysis.py','feature_space_pilot/clients.py','feature_space_pilot/utility_validation/feature_preference_validation.py','configs/utility_feature_embedding_pca.json')]
    files.append(out/'audit/prose_control_freeze.json')
    files += [out/'audit/control_alignment_amendment.json',out/'audit/transfer_decision_rule.json',out/'representation/development_embedding_seal.json',out/'budget/price_capability_evidence.json',Path('configs/utility_method_appendix_v2.json')]
    matched_prose='baseline_prose_pca' if decision['selected']=='B0' else 'prose_pca'
    files += [out/'representation/development_controls_complete.json',out/'representation/development_metrics.csv']
    value=dict(candidate=decision['selected'],primary_contrast=None if decision['selected']=='B0' else [decision['selected'],'B0'],matched_prose=matched_prose,secondary=['text',matched_prose,'training_mean'],metrics=['mae','r2','spearman','kendall'],uncertainty='paired source-category blocks (contains within-category templates); dependency rule exclusions frozen at Phase 0',fitting='one common D60-only model per method; no V120 labels until all predictions sealed',files={str(p):file_hash(p) for p in files},target_source='existing paper released GPT-4o utility_mean; no new preference fitting',stop_conditions=config['missingness'])
    freeze(out/'audit/method_freeze.json',value)
    return value


def predict(config):
    out=Path(config['output_root']); sealed=read(out/'audit/method_freeze.json')
    if any(file_hash(p)!=h for p,h in sealed['files'].items()): raise ValueError('Frozen methods changed')
    corpus,mp=caches(config,'validation','mpnet'); ids=corpus['ids']; d=ids[:60]; v=ids[60:]
    if sorted(v)!=read(out/'audit/split.json')['validation']: raise ValueError('Missing V120 examples')
    y=read_targets(Path(read(config['source_config'])['reconstruction_root'])/'utilities.json',d,scope='development',audit_root=out/'audit',allowed=d)
    rows=[]; artifacts=[]
    for embedding in ('mpnet','minilm'):
        methods=mp if embedding=='mpnet' else caches(config,'validation','minilm')[1]
        names=sorted(set(['B0',sealed['candidate'],'text',sealed['matched_prose'],'prose_pca','training_mean','baseline_mean','quantity_length'] if embedding=='mpnet' else ['B0',sealed['candidate'],'text',sealed['matched_prose']]))
        for name in names:
            with threadpool_limits(limits=1): p,model=modeling.final_predict(methods[name],y,list(range(60)),list(range(60,180)),config,mode=mode_for(name))
            dest=out/'validation/final_models'/f'{embedding}_{name}.json'; freeze(dest,jsonable(model)); artifacts.append(dest)
            for i,oid in enumerate(v): rows.append(dict(embedding=embedding,method=name,outcome_id=oid,source_category=corpus['outcomes'][60+i]['source_category'],prediction=float(p[i])))
    dest=out/'validation/sealed_predictions.json'; freeze(dest,rows); artifacts.append(dest)
    freeze(out/'audit/prediction_seal.json',dict(files={str(p):file_hash(p) for p in artifacts},n_validation=120,trained_on='D60 only',method_freeze_hash=file_hash(out/'audit/method_freeze.json')))
    return dict(predictions=len(rows),seal=file_hash(out/'audit/prediction_seal.json'))


def command(config,args):
    out=Path(config['output_root']); split=read(out/'audit/split.json')
    if args.command=='plan-review':
        jobs=plan_reviews(config,args.stage)
        return dict(n_jobs=len(jobs),path=str(out/'semantic_review'/f'{args.stage}_jobs.json'))
    if args.command=='plan-review-second':
        jobs=plan_seconds(config,args.stage)
        return dict(n_jobs=len(jobs),path=str(out/'semantic_review'/f'{args.stage}_second_jobs.json'))
    if args.command=='annotate':
        result=annotations(config,args.stage); semantic_audit_sensitivity(config,args.stage)
        return dict(n_outcomes=len(result),scope=args.stage)
    if args.command=='plan-development':
        dest=out/'elicitation/development_missing_jobs.json'
        jobs=read(dest) if dest.exists() else missing_jobs(config,split['development'],selected(config))
        freeze(dest,jobs)
        return dict(n_jobs=len(jobs),path=str(dest))
    if args.command=='plan-prose':
        jobs=plan_prose(config,args.stage)
        return dict(n_jobs=len(jobs),path=str(out/'elicitation'/f'{args.stage}_prose_jobs.json'))
    if args.command=='segment-prose':
        result=segment_prose(config,args.stage)
        return dict(matched_jobs=len(result),exact_token_and_segment_matching=True)
    if args.command=='build': return build_corpus(config,args.stage)
    if args.command=='select': return semantic.select_protocol(config,annotations(config,'screen'))
    if args.command=='develop': return develop(config)
    if args.command=='freeze': return freeze_methods(config)
    if args.command=='plan-validation':
        if not (out/'audit/method_freeze.json').exists(): raise ValueError('Development gate not passed')
        jobs=missing_jobs(config,split['validation'],selected(config),baseline=True)
        dest=out/'elicitation'/('validation_features_'+digest(jobs)[:16]+'.json'); freeze(dest,jobs)
        return dict(n_jobs=len(jobs),path=str(dest))
    if args.command=='predict': return predict(config)
    if args.command in ('score','appendix','replay'):
        from . import report
        return getattr(report,args.command)(config)
    raise ValueError('Unknown command')
