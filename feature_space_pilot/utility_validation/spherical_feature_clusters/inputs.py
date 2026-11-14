"""Canonical source resolution and enforceable utility-free semantic I/O."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import json
import sys

import numpy as np

from ...io import file_hash,digest
from ..storage import freeze
from ..feature_interpretation.audit import read,table

ACTIVE=ContextVar('spherical_semantic_guard',default=None)
FORBIDDEN=('contributions','final_models','development_models','frozen_directions',
           'utilities.json','sealed_predictions','outcome_predictions','target_reuse',
           'feature_classes','taxonomy_amendment','taxonomy.json','codebook.json')


def _audit(event,args):
    allowed=ACTIVE.get()
    if allowed is None or event!='open' or not isinstance(args[0],(str,bytes)):return
    name=str(Path(args[0]).resolve());mode=args[1]
    # Disallow sensitive inputs even when they could be reached via a symlink.
    if isinstance(mode,str) and any(c in mode for c in 'wax') and 'r' not in mode:return
    if any(part in name for part in FORBIDDEN):raise PermissionError('Semantic stage forbids utility/model/old-taxonomy input: '+name)
    # Exact source allowlist is enforced by load() and validated manifests;
    # output reads and Python/numerical library infrastructure are nonsensitive.
    if name.endswith(('.json','.csv','.npy')) and '/artifacts/' in name and name not in allowed:
        raise PermissionError('Semantic stage cannot read an unregistered data artifact: '+name)


sys.addaudithook(_audit)


@contextmanager
def semantic_guard(paths):
    token=ACTIVE.set({str(Path(p).resolve()) for p in paths})
    try:yield
    finally:ACTIVE.reset(token)


RAW_FIELDS={'feature_id','cohort','outcome_id','outcome_text','source_category','proposition',
            'job_id','generation_id','index','embedding_id','embedding_source','embedding_row'}


def validate_text_row(row):
    if set(row)-RAW_FIELDS or not isinstance(row.get('proposition'),str):raise ValueError('Utility-free raw text schema forbids labels and model values')


def source_paths(config):
    root=Path(config['canonical_root']);old=read(config['embedding_config']);native=Path(old['output_root'])/old['run_id']/'feature_embeddings/mpnet'
    return dict(corpus=root/'representation/validation_corpus.json',
                native_inventory=root/'audit/native_inventory.json',
                validation_manifest=root/'representation/validation_mpnet.manifest.json',
                validation_vectors=root/'representation/validation_mpnet.npy',
                embedding_seal=root/'representation/validation_embedding_seal.json',
                native_manifest=native/'manifest.json',native_vectors=native/'features.npy')


def load(config):
    paths=source_paths(config)
    with semantic_guard(paths.values()):
        corpus=read(paths['corpus']);inventory=read(paths['native_inventory'])
        vm=read(paths['validation_manifest']);nm=read(paths['native_manifest']);seal=read(paths['embedding_seal'])
        for key in ['corpus','validation_manifest','validation_vectors']:
            p=paths[key]
            if file_hash(p)!=seal['files'][str(p)]:raise ValueError('Canonical embedding seal differs')
        if vm['model']!=config['model'] or nm['model']!=config['model']:raise ValueError('Wrong embedding model/revision/dimension')
        if file_hash(paths['native_vectors'])!=nm['vector_hashes']['features']:raise ValueError('Original D60 embedding hash differs')
        if nm['feature_row_ids']!=[r['row_id'] for r in inventory['features']]:raise ValueError('Native D60 row order differs')
        all_e=np.load(paths['validation_vectors'],allow_pickle=False);old_e=np.load(paths['native_vectors'],allow_pickle=False)
        if vm['input_ids']!=[r['id'] for r in corpus['rows']]:raise ValueError('V120 matrix row order differs')
        native={(r['job_id'],r['within_list_index']):(i,r) for i,r in enumerate(inventory['features'])}
        oo={r['outcome_id']:r for r in corpus['outcomes']};a={r['outcome_id']:r for r in corpus['assignments'] if r['source']=='baseline'}
        rows=[];vectors=[]
        for outcome_index,oid in enumerate(corpus['ids']):
            for j in a[oid]['indices']:
                r=corpus['rows'][j];is_d=outcome_index<60
                if is_d:
                    ni,nr=native[r['job_id'],r['index']]
                    if nr['proposition']!=r['text'] or nr['outcome_id']!=oid:raise ValueError('Original D60 provenance join mismatch')
                    v=old_e[ni];embedding_source=str(paths['native_vectors']);embedding_row=ni
                else:v=all_e[j];embedding_source=str(paths['validation_vectors']);embedding_row=j
                clean=dict(feature_id=r['id'],cohort='D60' if is_d else 'V120',outcome_id=oid,
                           outcome_text=oo[oid]['outcome_text'],source_category=oo[oid]['source_category'],
                           proposition=r['text'],job_id=r['job_id'],generation_id=r['job_id'],index=r['index'],
                           embedding_id=nm['feature_row_ids'][embedding_row] if is_d else vm['input_ids'][j],
                           embedding_source=embedding_source,embedding_row=embedding_row)
                validate_text_row(clean);rows.append(clean);vectors.append(v)
        e=np.asarray(vectors,float)
        if e.shape!=(2827,768) or len({r['feature_id'] for r in rows})!=2827 or sum(r['cohort']=='D60' for r in rows)!=944:raise ValueError('Native inventory changed or duplicated')
        if not np.allclose(np.linalg.norm(e,axis=1),1,atol=1e-5,rtol=0):raise ValueError('Pinned normalized MPNet vectors required')
    return rows,e,paths


def audit(config):
    root=Path(config['output_root']);root.mkdir(parents=True,exist_ok=True)
    if (root/'audit/preservation.json').exists():return verify_preservation(config)
    prior={}
    roots=['docs','configs','scripts','data/utility_validation','feature_space_pilot','tests',
           'artifacts/utility_method_appendix_v2','artifacts/utility_feature_interpretation_v1','artifacts/utility_taxonomy_amendment_v2']
    for directory in map(Path,roots):
        for p in directory.rglob('*'):
            if p.is_file() and '__pycache__' not in p.parts and 'spherical_feature_clusters' not in str(p) and p.name!='.DS_Store':prior[str(p)]=file_hash(p)
    for p in [Path('README.md'),Path('PRD_Spherical_KMeans_Semantic_Feature_Discovery.md'),*Path('artifacts').rglob('*budget*.jsonl')]:
        if p.is_file():prior[str(p)]=file_hash(p)
    freeze(root/'audit/preservation.json',prior);freeze(root/'audit/config.json',config)
    rows,e,paths=load(config)
    manifest=dict(paths={k:str(p) for k,p in paths.items()},hashes={str(p):file_hash(p) for p in paths.values()},
       n_occurrences=len(rows),n_d60=944,n_v120=1883,dimension=768,model=config['model'],
       row_order_hash=digest([r['feature_id'] for r in rows]),raw_metadata_hash=digest(rows),
       raw_norm_max_error=float(np.max(abs(np.linalg.norm(e,axis=1)-1))),
       data_copied=False,source_of_truth='Existing canonical manifests/vectors, original D60 native vectors restored by provenance join.',
       prior_investigator_exposure=True,api_calls=0,paid_cost_usd=0)
    freeze(root/'audit/source_manifest.json',manifest)
    return manifest


def verify_preservation(config):
    p=Path(config['output_root'])/'audit/preservation.json';prior=read(p)
    changed=[name for name,h in prior.items() if not Path(name).is_file() or file_hash(name)!=h]
    if changed:raise ValueError('Preserved scientific artifact changed: '+str(changed[:5]))
    return dict(scientific_files_unchanged=len(prior),excluded_os_metadata='.DS_Store',api_calls=0)
