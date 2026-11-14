"""Read-only export from sealed artifacts. No fitting, encoding, or provider calls.

Run from repository root: .venv/bin/python handoffs/luna_feature_ood_v1/export.py
Only this handoff directory is written. Source receipts/journals and encoder binaries
are never copied. Candidate selection is exploratory and uses frozen Luna weights.
"""
from pathlib import Path
from collections import defaultdict
import csv
import hashlib
import json
import shutil
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[1]
SOURCE=REPO/'artifacts/utility_luna_feature_transfer_v1'
SOURCES={}


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def relative(path):return str(Path(path).resolve().relative_to(REPO))


def source(path):
    path=Path(path);SOURCES[relative(path)]=sha(path);return path


def read(path):return json.loads(source(path).read_text())


def csvread(path):
    with source(path).open() as f:return list(csv.DictReader(f))


def write_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n')


def csvwrite(path,rows):
    rows=list(rows)
    if not rows:raise ValueError('Empty export '+str(path))
    with Path(path).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,ensure_ascii=False,sort_keys=True) if isinstance(v,(dict,list)) else v for k,v in r.items()})


def normalized(text):
    # No stemming, punctuation/negation removal, or embedding-based merging.
    return ' '.join(text.casefold().split())


def decompose(model,e,owner):
    ridge=model['ridge'];e=np.asarray(e,float);owner=np.asarray(owner,int)
    reference=np.asarray(ridge['mean'],float)
    direction=np.asarray(ridge['weights'],float)/np.asarray(ridge['scale'],float)
    counts=np.bincount(owner)
    if not (counts>0).all():raise ValueError('Missing original outcome')
    raw=(e-reference)@direction
    pooled=raw/counts[owner]
    intercept=float(ridge['intercept'])
    reconstructed=intercept+np.bincount(owner,weights=pooled,minlength=len(counts))
    return raw,pooled,reconstructed,dict(reference_id='outcome_balanced_training_feature_mean',reference_embedding=reference.tolist(),embedding_direction=direction.tolist(),reference_score=intercept,reference_is_unit_normalized=False,reference_definition='Saved Ridge scaler mean: unweighted mean of the 510 pooled outcome feature vectors; not occurrence-weighted',unpooled_formula='(e_i-reference) dot (ridge.weights/ridge.scale)',pooled_formula='unpooled_i / n_native_occurrences_in_outcome',reconstruction_formula='ridge.intercept + sum(pooled_i for original outcome)',counterfactual_warning='Signed attribution relative to a fixed embedding, not a context-independent preference or causal intervention effect')


def annotations():
    maps=defaultdict(dict)
    paths={
        'historical_semantic_judgment':REPO/'artifacts/utility_method_appendix_v2/semantic_review/all_annotated_features.csv',
        'historical_taxonomy':REPO/'artifacts/utility_feature_interpretation_v1/semantic/feature_to_class_mapping.csv',
        'historical_spherical_assignment':REPO/'artifacts/utility_spherical_feature_clusters_v1/cluster_assignments.csv',
    }
    for label,path in paths.items():
        for r in csvread(path):
            key=(r['job_id'],int(r['index']))
            if label in maps[key]:
                # Same occurrence appears under multiple study arms, not extra features.
                a={k:v for k,v in maps[key][label].items() if k!='arm'};b={k:v for k,v in r.items() if k!='arm'}
                if a!=b:raise ValueError('Conflicting inherited annotation '+str(key))
            else:maps[key][label]=r
    quality=read(SOURCE/'corpus510/QUALITY_REVIEW.json');notes={r['id']:r['finding'] for r in quality['issues_and_examples']}
    return maps,notes


def main():
    seal=read(SOURCE/'final510/FINAL_MODEL_SEAL.json')
    for path,expected in seal['files'].items():
        if sha(REPO/path)!=expected:raise ValueError('Frozen model seal differs: '+path)
    crosswalk=csvread(SOURCE/'audit/outcome_crosswalk.csv')
    native=csvread(SOURCE/'corpus510/feature_corpus_510.csv')
    predictions=csvread(SOURCE/'final510/predictions.csv')
    e=np.load(source(SOURCE/'corpus510/features.npy'))
    owner=np.load(source(SOURCE/'corpus510/owners.npy'))
    text=np.load(source(SOURCE/'corpus510/text.npy'))
    if len(crosswalk)!=510 or len(native)!=8046 or e.shape!=(8046,768) or text.shape!=(510,768):raise ValueError('Roster/corpus shape differs')
    if not np.array_equal(owner,[int(r['id']) for r in native]):raise ValueError('Native ownership alignment changed')
    if not all(r['status']=='native' for r in native):raise ValueError('Unexpected fallback; requires separate attribution convention')
    for array in (e,text):
        if not np.isfinite(array).all() or not np.allclose(np.linalg.norm(array,axis=1),1,atol=1e-5,rtol=0):raise ValueError('Nonunit original vectors')
    pred={(r['target_variant'],r['method'],int(r['id'])):float(r['prediction']) for r in predictions}
    models={}
    for path in sorted((SOURCE/'final510/models').glob('*.json')):
        models[path.stem]=read(path);destination=HERE/'frozen_models'/path.name;destination.parent.mkdir(exist_ok=True);shutil.copyfile(source(path),destination)
    for filename in ('inference_contract.json','FINAL_MODEL_SEAL.json','training_distribution.json'):
        shutil.copyfile(source(SOURCE/'final510'/filename),HERE/'frozen_models'/filename)
    for filename in ('generation_spec.lock.json','corpus_manifest.json'):
        shutil.copyfile(source(SOURCE/'corpus510'/filename),HERE/'frozen_models'/filename)
    encoder_config=read(REPO/'configs/utility_feature_embedding_pca.json')
    shutil.copyfile(source(REPO/'configs/utility_feature_embedding_pca.json'),HERE/'frozen_models/encoder_source_config.json')
    write_json(HERE/'frozen_models/preprocessing.json',dict(encoder=encoder_config['models']['mpnet'],normalize_each_occurrence=True,pooling='arithmetic native occurrence mean, no deduplication or re-normalization after pooling',category_labels_are_predictors=False,final_models={key:dict(mode=m['mode'],alpha=m['alpha'],k=m['k'],sha256=sha(HERE/'frozen_models'/(key+'.json'))) for key,m in models.items()},original_encoder_contract='inference_contract.json',encoder_binaries_exported=False))
    outcomes=[]
    for i,o in enumerate(crosswalk):
        if int(o['id'])!=i:raise ValueError('Original source order changed')
        row=dict(outcome_id=i,legacy_outcome_id=o['outcome_id'],description=o['description'],source_category=o['category'],description_sha256=o['description_sha256'],luna_source_augmented_utility=float(o['source_augmented_mean']),luna_observed_only_utility=float(o['observed_only_mean']))
        for variant in ('source_augmented','observed_only'):
            for method in ('baseline_mean','text','B0'):row[variant+'_'+method+'_prediction']=pred[variant,method,i]
        outcomes.append(row)
    csvwrite(HERE/'outcomes.csv',outcomes)
    annotation_map,qa_notes=annotations();features=[];counts=np.bincount(owner)
    for i,r in enumerate(native):
        ann=annotation_map.get((r['job_id'],int(r['index'])),{})
        for a in ann.values():
            if a['proposition']!=r['verbatim_feature'] or a['outcome_id']!=r['outcome_id']:raise ValueError('Inherited annotation identity mismatch')
        flags=[]
        j=ann.get('historical_semantic_judgment',{})
        if j.get('support') in ('speculative','contradictory'):flags.append('inherited_'+j['support'])
        if j.get('restatement')=='True':flags.append('inherited_restatement')
        if j.get('critical')=='True':flags.append('inherited_critical')
        tax=ann.get('historical_taxonomy',{})
        for field in ('ambiguous','uncodable'):
            if tax.get(field)=='True':flags.append('inherited_'+field)
        features.append(dict(feature_row_id='native_'+str(i).zfill(5),embedding_row=i,outcome_id=int(r['id']),legacy_outcome_id=r['outcome_id'],verbatim_feature=r['verbatim_feature'],generation_id=r['job_id'],run=int(r['run']),within_run_position=int(r['feature_idx']),source_embedding_row=r['embedding_ref'],source_category=r['category'],n_native_features=int(counts[int(r['id'])]),encoder_revision=r['encoder_revision'],prompt_hash=r['prompt_hash'],source_receipt_path=r['source_receipt'],source_receipt_sha256=r['receipt_sha256'],annotation_status='inherited_AI_assisted' if ann else 'not_annotated',existing_annotations=ann,quality_flags=flags,outcome_level_QA_note=qa_notes.get(int(r['id']),'')))
    csvwrite(HERE/'features.csv',features)
    primary=models['source_augmented_baseline_mean'];raw,pooled,reconstructed,reference=decompose(primary,e,owner)
    observed_raw,_,_,_=decompose(models['observed_only_baseline_mean'],e,owner)
    csvwrite(HERE/'feature_contributions.csv',[dict(outcome_id=f['outcome_id'],feature_row_id=f['feature_row_id'],embedding_row=i,verbatim_feature=f['verbatim_feature'],unpooled_signed_score=float(raw[i]),pooled_contribution=float(pooled[i]),pool_weight=float(1/counts[owner[i]]),outcome_prediction=pred['source_augmented','baseline_mean',int(owner[i])],reference_id=reference['reference_id'],reference_intercept=reference['reference_score'],observed_only_unpooled_signed_score=float(observed_raw[i])) for i,f in enumerate(features)])
    write_json(HERE/'contribution_reference.json',reference)
    expected=np.array([pred['source_augmented','baseline_mean',i] for i in range(510)])
    errors=np.abs(reconstructed-expected)
    if errors.max()>1e-10:raise ValueError('Contribution reconstruction failed')
    csvwrite(HERE/'reconstruction.csv',[dict(outcome_id=i,n_native_features=int(counts[i]),saved_prediction=float(expected[i]),reference_intercept=reference['reference_score'],sum_pooled_contributions=float(reconstructed[i]-reference['reference_score']),reconstructed_prediction=float(reconstructed[i]),absolute_error=float(errors[i])) for i in range(510)])
    np.savez_compressed(HERE/'feature_vectors.npz',feature_embeddings=e,feature_owner=owner,outcome_text_embeddings=text,feature_row_ids=np.array([r['feature_row_id'] for r in features]),outcome_ids=np.arange(510,dtype=np.int64))
    from candidates import build_candidates
    candidate_stats=build_candidates(HERE,features,outcomes,e,raw,pooled,observed_raw,csvwrite,write_json)
    for filename in ('COMPLETION_SEAL.json','COMPLETION_MANIFEST.jsonl'):
        source(SOURCE/filename)
    write_json(HERE/'SOURCE_MANIFEST.json',dict(source_root=relative(SOURCE),source_git_commit='58a0631',files=SOURCES,all_sources_read_only=True,primary_model='source_augmented_baseline_mean',no_api_calls=True))
    write_json(HERE/'integrity.json',dict(original_outcomes=510,native_occurrences=len(features),unique_exact_propositions=len({normalized(r['verbatim_feature']) for r in features}),features_with_inherited_annotations=sum(bool(r['existing_annotations']) for r in features),feature_vector_shape=list(e.shape),feature_vector_dtype=str(e.dtype),outcome_text_shape=list(text.shape),max_contribution_reconstruction_error=float(errors.max()),reconstruction_tolerance=1e-10,models_exported=sorted(models),candidate_statistics=candidate_stats,api_calls=0,refits=0,novel_outcomes=0))
    print('Exported510 outcomes /8046 native occurrences; maximum contribution reconstruction error',errors.max())


if __name__=='__main__':main()
