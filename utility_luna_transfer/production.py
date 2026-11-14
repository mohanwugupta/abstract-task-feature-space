"""Complete original baseline corpus and freeze all-source training-only models."""
from pathlib import Path
import os
import subprocess
import json
from datetime import datetime,timezone
import numpy as np
from threadpoolctl import threadpool_limits

from utility_engineering_replication.common import freeze,read,table,digest
from feature_space_pilot.utility_validation.method_appendix.modeling import Cache
from feature_space_pilot.utility_validation.analysis import fit_ridge
from feature_space_pilot.utility_validation.embedding_pca.embeddings import array_once,validate_vectors,MODEL_FILES
from . import inputs,statistics,inference
from .inputs import ROOT,LUNA,VARIANTS,sha,REVISION
from .workflow import CONFIG,gate,seal

PYTHON='artifacts/utility_embedding_pca/python_deps/inference_env/bin/python'


def encode(rows,path):
    path=Path(path)
    inp=path.with_suffix('.inputs.json');freeze(inp,rows)
    if not path.exists():
        subprocess.run([PYTHON,'-m','feature_space_pilot.utility_validation.method_appendix.worker','encode',str(inp),str(path),'--model','mpnet'],env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false'),check=True)
    x=np.load(path);validate_vectors(x,len(rows),768);return x


def validate_coverage(rows):
    if len(rows)!=510 or {r['id'] for r in rows}!=set(range(510)) or any(r['status'] not in ('complete','empty_text_fallback') for r in rows):raise ValueError('510 complete original outcomes or justified explicit empty-list fallback required')


def corpus(d):
    # Later QA files extend the run, not the already frozen vector/corpus snapshot.
    # Reuse that snapshot by content hash instead of rebuilding a glob-based manifest.
    if (ROOT/'corpus510/corpus_manifest.json').exists():
        manifest=read(ROOT/'corpus510/corpus_manifest.json');inputs.verify_files(manifest['files'])
        from .final_audit import verify_receipts
        verify_receipts()
        with (ROOT/'corpus510/features.jsonl').open() as f:rows=[json.loads(line) for line in f]
        coverage=inputs.csv_rows(ROOT/'corpus510/coverage.csv');validate_coverage([dict(r,id=int(r['id'])) for r in coverage])
        e=np.load(ROOT/'corpus510/features.npy');text=np.load(ROOT/'corpus510/text.npy');owner=np.load(ROOT/'corpus510/owners.npy')
        validate_vectors(e,len(rows),768);validate_vectors(text,510,768)
        return Cache(e,owner,text,[r['category'] for r in d.crosswalk],max_k=20),rows
    records={}
    for r in d.records:
        if r['variant']=='C8' and r['run'] in (1,2):records.setdefault(r['outcome_id'],[]).append(r)
    for p in (ROOT/'corpus510/generation_receipts').glob('*/result.json'):
        r=read(p);records.setdefault(r['outcome_id'],[]).append(dict(r,receipt=str(p)))
    oldvectors={(r['job_id'],r['index']):d.features[i] for i,r in enumerate(d.rows)}
    oldtext={oid:d.text[i] for i,oid in enumerate(d.ids)}
    newrows=[];feature_rows=[];coverage=[];owner=[];toembed=[];texts_toembed=[]
    from .generation import make_job
    for o in d.crosswalk:
        oid=o['outcome_id'];rr=inputs.baseline_records(records.get(oid,[]));nf=sum(len(r['features']) for r in rr)
        coverage.append(dict(id=o['id'],outcome_id=oid,status='complete' if nf else 'empty_text_fallback',calls=2,n_native_features=nf,category=o['category']))
        if oid not in oldtext:texts_toembed.append(dict(id=oid,text=o['description']))
        for r in rr:
            if r.get('native_receipt'):receipt=r['native_receipt']
            else:receipt=r.get('receipt',str(inputs.SEMANTIC/'elicitation/receipts'/r['job_id']/'result.json'))
            for k,t in enumerate(r['features']):
                key=(r['job_id'],k);idx=len(feature_rows)
                row=dict(id=o['id'],category=o['category'],description_hash=o['description_sha256'],outcome_id=oid,run_id=r['job_id'],job_id=r['job_id'],run=r['run'],feature_idx=k,index=k,verbatim_feature=t,embedding_ref='features.npy#'+str(idx),prompt_hash=digest(make_job(dict(outcome_id=oid,outcome_text=o['description']),r['run'])['payload']),encoder_revision=REVISION,status='native',source_receipt=receipt,receipt_sha256=sha(receipt))
                feature_rows.append(row);owner.append(o['id'])
                if key not in oldvectors:toembed.append(dict(id=str(idx),text=t))
        if not nf:
            idx=len(feature_rows);feature_rows.append(dict(id=o['id'],category=o['category'],description_hash=o['description_sha256'],outcome_id=oid,run_id='explicit_empty_text_fallback',job_id='empty_'+oid,run=0,feature_idx=-1,index=-1,verbatim_feature=o['description'],embedding_ref='features.npy#'+str(idx),prompt_hash=None,encoder_revision=REVISION,status='empty_text_fallback',source_receipt=[r['job_id'] for r in rr],receipt_sha256=None));owner.append(o['id'])
    validate_coverage(coverage);inputs.unique_occurrences(feature_rows)
    newvec=encode(toembed,ROOT/'corpus510/new_feature_vectors.npy') if toembed else np.empty((0,768),np.float32)
    newtext=encode(texts_toembed,ROOT/'corpus510/new_text_vectors.npy') if texts_toembed else np.empty((0,768),np.float32)
    textmap=dict(oldtext,**{r['id']:newtext[i] for i,r in enumerate(texts_toembed)})
    text=np.asarray([textmap[r['outcome_id']] for r in d.crosswalk],dtype=np.float32)
    newmap={int(r['id']):newvec[i] for i,r in enumerate(toembed)}
    e=np.asarray([text[r['id']] if r['status']=='empty_text_fallback' else oldvectors[(r['job_id'],r['index'])] if (r['job_id'],r['index']) in oldvectors else newmap[i] for i,r in enumerate(feature_rows)],dtype=np.float32)
    validate_vectors(e,len(e),768);validate_vectors(text,510,768)
    array_once(ROOT/'corpus510/features.npy',e);array_once(ROOT/'corpus510/text.npy',text);array_once(ROOT/'corpus510/owners.npy',np.asarray(owner,int))
    table(ROOT/'corpus510/feature_corpus_510.csv',feature_rows);table(ROOT/'corpus510/coverage.csv',coverage)
    # Immutable original occurrence sentences, including true repetitions; no utility filter.
    p=ROOT/'corpus510/features.jsonl';content=''.join(json.dumps(r,sort_keys=True,ensure_ascii=False)+'\n' for r in feature_rows)
    if p.exists() and p.read_text()!=content:raise ValueError('Immutable corpus changed')
    p.write_text(content)
    spec=read(ROOT/'corpus510/generation_spec.lock.json');selected=set(spec['qa_original_ids']);qa=[]
    for r in feature_rows:
        if r['id'] in selected:qa.append({k:r[k] for k in ('id','outcome_id','run','feature_idx','verbatim_feature','status')})
    table(ROOT/'corpus510/utility_blind_QA_sample.csv',qa)
    freeze(ROOT/'corpus510/corpus_manifest.json',dict(n_outcomes=510,n_native_features=sum(r['status']=='native' for r in feature_rows),n_fallbacks=sum(r['status']=='empty_text_fallback' for r in feature_rows),encoder_revision=REVISION,utility_filtering=False,old_occurrences_reused=len(oldvectors),new_feature_occurrences=len(toembed),files={str(p):sha(p) for p in (ROOT/'corpus510').glob('*') if p.is_file() and p.name not in ('corpus_manifest.json',)},semantic_QA='Utility-blind deterministic 24-outcome original sentence audit; basic structural/provenance and conservative lexical flags only, no human validation'))
    return Cache(e,np.asarray(owner,int),text,[r['category'] for r in d.crosswalk],max_k=20),feature_rows


def fit(cache,y,mode,*,components=None,alphas=None):
    """Production hyperselection: fixed leave-one-source-category-out training CV."""
    components=CONFIG['components'] if components is None else components;alphas=CONFIG['alphas'] if alphas is None else alphas;y=np.asarray(y,float)
    if y.shape!=(cache.n,) or not np.isfinite(y).all():raise ValueError('Aligned finite source training targets required')
    groups=np.asarray(cache.groups);folds=[dict(train=np.flatnonzero(groups!=g).tolist(),test=np.flatnonzero(groups==g).tolist()) for g in sorted(set(groups))]
    candidates=[]
    with threadpool_limits(limits=1):
        for k in (components if mode=='pca' else [None]):
            if mode=='pca' and any(k>cache.pca(f['train'])['n_components'] for f in folds):continue
            for alpha in alphas:
                pred=np.empty(cache.n)
                for f in folds:pred[f['test']]=cache.operator(mode,f['train'],f['test'],k,alpha)@y[f['train']]
                candidates.append(dict(k=k,alpha=alpha,mae=float(np.abs(y-pred).mean())))
        chosen=min(candidates,key=lambda c:c['mae']);train=list(range(cache.n));x=cache.predictors(mode,train,chosen['k']);ridge=fit_ridge(x,y,alpha=chosen['alpha'],minimum_count=0)
        model=dict(mode=mode,k=chosen['k'],alpha=chosen['alpha'],ridge=ridge,training_indices=train,cv_folds=folds,selection_protocol='leave-one-source-category-out training CV',selection=candidates,cv_scope='training only; no OOD validation claim')
        if mode=='pca':model['pca']=cache.pca(train)
        pred=inference.score_vectors(model,cache.e,cache.owner,cache.text)
    return model,pred


def run(d):
    if (ROOT/'final510/FINAL_MODEL_SEAL.json').exists():return verify()
    gate('PHASE2_SEAL.json');cache,rows=corpus(d);predrows=[]
    from .quality import require_review
    require_review()
    for v in VARIANTS:
        for m in ('baseline_mean','text','B0'):
            print('PRODUCTION',v,m,flush=True)
            model,pred=fit(cache,d.targets[v],inputs.METHODS[m]);model.update(source_fit_variant=v,source_fit_sha256=d.target_hashes[v],training_outcome_ids=[r['outcome_id'] for r in d.crosswalk],original_ids=list(range(510)),encoder_revision=REVISION,corpus_manifest_sha256=sha(ROOT/'corpus510/corpus_manifest.json'),target_normalization='Source mean-centered Gaussian mu divided by torch.std(mu)+1e-5; original normalized mean targets are unchanged',no_future_retuning=True)
            freeze(ROOT/'final510/models'/(v+'_'+m+'.json'),model)
            predrows.extend(dict(id=r['id'],outcome_id=r['outcome_id'],category=r['category'],target_variant=v,method=m,target=float(d.targets[v][r['id']]),prediction=float(pred[r['id']]),scope='in-sample original training score; not OOD or generalization evidence') for r in d.crosswalk)
    table(ROOT/'final510/predictions.csv',predrows)
    freeze(ROOT/'final510/training_distribution.json',dict(n_original_outcomes=510,n_categories=len(set(cache.groups)),n_native_or_fallback_feature_rows=len(cache.e),embedding_dimension=cache.e.shape[1],feature_count_quantiles=np.quantile(np.bincount(cache.owner),[0,.25,.5,.75,1]),targets={v:dict(mean=float(d.targets[v].mean()),sd_ddof1=float(d.targets[v].std(ddof=1)),minimum=float(d.targets[v].min()),maximum=float(d.targets[v].max())) for v in VARIANTS},category_sizes={g:cache.groups.count(g) for g in sorted(set(cache.groups))},scope='Source training distribution diagnostics; no in-sample validation metric'))
    ec=read('configs/utility_feature_embedding_pca.json');folder=Path(ec['output_root'])/'models'/('mpnet_'+REVISION)
    contract=dict(interface='utility_luna_transfer.inference.predict_outcomes',schema=dict(description='verbatim original-format string',generations='exactly two strict {outcome_id,features:[{proposition}]} objects; no continuation'),default_model='source_augmented_baseline_mean',encoder_revision=REVISION,dimension=768,normalization='per-occurrence L2 then arithmetic native mean',empty_fallback='both successful empty lists only: original-text vector',rank='descending minimum rank only when explicit comparison_set is supplied; otherwise null',inference_python=PYTHON,encoder_files={str(folder/f):sha(folder/f) for f in MODEL_FILES},implementation_files={str(p):sha(p) for p in Path('utility_luna_transfer').glob('*.py')}|{str(Path('feature_space_pilot/utility_validation/method_appendix/worker.py')):sha('feature_space_pilot/utility_validation/method_appendix/worker.py'),'configs/utility_feature_embedding_pca.json':sha('configs/utility_feature_embedding_pca.json')},api_calls=0,preference_labels_required=False)
    freeze(ROOT/'final510/inference_contract.json',contract)
    # Frozen before reading held-out response data for the all510 production check.
    freeze(ROOT/'final510/FINAL_MODEL_SEAL.json',dict(sealed_at_utc=datetime.now(timezone.utc).isoformat(),files={str(p):sha(p) for p in (ROOT/'final510').rglob('*') if p.is_file()}|{str(p):sha(p) for p in (ROOT/'corpus510/QUALITY_REVIEW.json',ROOT/'corpus510/QA_blinded_packet.json',ROOT/'corpus510/GENERATION_RECEIPT_MANIFEST.json')},corpus_manifest_sha256=sha(ROOT/'corpus510/corpus_manifest.json'),training_ids=list(range(510)),source_fits=d.target_hashes,primary='source_augmented_baseline_mean',source_utility_version=sha(LUNA/'utilities_luna.csv'),source_utility_sealed_at=read(LUNA/'COMPLETION_SEAL.json')['sealed_at_utc'],code_revision={str(p):sha(p) for p in Path('utility_luna_transfer').glob('*.py')},generation_spec_sha256=sha(ROOT/'corpus510/generation_spec.lock.json'),never_retune_after_future_ood=True))
    allpairrows=[];metrics={};edges=inputs.csv_rows(LUNA/'holdout_edges.csv')
    for v in VARIANTS:
        metrics[v]={}
        for m in ('baseline_mean','text','B0'):
            pp,summary=statistics.pairs(edges,{int(r['id']):float(r['prediction']) for r in predrows if r['target_variant']==v and r['method']==m});metrics[v][m]=summary
            allpairrows.extend(dict(target_variant=v,method=m,category_a=d.crosswalk[r['a']]['category'],category_b=d.crosswalk[r['b']]['category'],same_category=d.crosswalk[r['a']]['category']==d.crosswalk[r['b']]['category'],**r) for r in pp)
    table(ROOT/'final510/heldout_choice_check.csv',allpairrows)
    subgroup=[]
    for v in VARIANTS:
        for m in ('baseline_mean','text','B0'):
            for g in sorted(set(cache.groups)):
                rr=[r for r in allpairrows if r['target_variant']==v and r['method']==m and (r['category_a']==g or r['category_b']==g)];resolved=[r for r in rr if not r['observed_tie']]
                subgroup.append(dict(target_variant=v,method=m,endpoint_category=g,edges=len(rr),resolved=len(resolved),errors=sum(not r['correct'] for r in resolved),note='Endpoint categories overlap; rows are not independent groups'))
    table(ROOT/'final510/heldout_category_errors.csv',subgroup)
    heldpairs={tuple(sorted([int(r['a']),int(r['b'])])) for r in edges};trainingpairs={tuple(sorted([int(r['a']),int(r['b'])])) for r in inputs.csv_rows(LUNA/'observed_edges.csv')};v120={r['id'] for r in d.crosswalk if r['split']=='V120'}
    if heldpairs&trainingpairs:raise ValueError('Held-out response edges overlap observed training edges')
    freeze(ROOT/'final510/heldout_metrics.json',dict(metrics=metrics,evaluated_at_utc=datetime.now(timezone.utc).isoformat(),scope='Independently sampled held-out responses on familiar original training outcomes; not OOD',pair_overlap=dict(original_heldout_edges=len(heldpairs),observed_training_edges=len(heldpairs&trainingpairs),earlier_v120_response_checks=sum(a in v120 and b in v120 for a,b in heldpairs)),model_seal_sha256=sha(ROOT/'final510/FINAL_MODEL_SEAL.json')))
    result=verify();freeze(ROOT/'verification/offline_replay.json',result)
    return result


def verify():
    for name in ('PHASE0_SEAL.json','PHASE1_SEAL.json','PHASE2_SEAL.json'):gate(name)
    inputs.verify_files(read(ROOT/'audit/INPUT_MANIFEST.json')['files'])
    final=read(ROOT/'final510/FINAL_MODEL_SEAL.json');inputs.verify_files(final['files']);inputs.verify_files(final['code_revision'])
    corpus=read(ROOT/'corpus510/corpus_manifest.json');inputs.verify_files(corpus['files'])
    contract=read(ROOT/'final510/inference_contract.json');inputs.verify_files(contract['encoder_files']);inputs.verify_files(contract['implementation_files'])
    e=np.load(ROOT/'corpus510/features.npy');owner=np.load(ROOT/'corpus510/owners.npy');text=np.load(ROOT/'corpus510/text.npy');rr=inputs.csv_rows(ROOT/'final510/predictions.csv');errors={}
    for v in VARIANTS:
        for m in ('baseline_mean','text','B0'):
            key=v+'_'+m;model=read(ROOT/'final510/models'/(key+'.json'));expected=np.array([float(r['prediction']) for r in rr if r['target_variant']==v and r['method']==m]);p=inference.score_vectors(model,e,owner,text);error=float(np.max(np.abs(expected-p)))
            if error>1e-10 or model['original_ids']!=list(range(510)):raise ValueError('Final native prediction reconstruction failed')
            errors[key]=error
    return dict(status='Six source-only final models replayed offline',max_absolute_errors=errors,tolerance=1e-10,n_original_outcomes=510,preference_api_calls=0)
