"""Fail-closed joins and exact native-vector reconstruction; never fits a model."""
from dataclasses import dataclass
from pathlib import Path
import csv
import hashlib
import json
import numpy as np

from utility_engineering_replication.common import read, freeze, table, digest
from feature_space_pilot.utility_validation.method_appendix.modeling import Cache, replay_model
from feature_space_pilot.utility_validation.method_appendix import semantic
from feature_space_pilot.utility_validation.embedding_pca.embeddings import validate_vectors

ROOT=Path('artifacts/utility_luna_feature_transfer_v1')
SEMANTIC=Path('artifacts/utility_method_appendix_v2')
LUNA=Path('artifacts/utility_engineering_luna_replication_v3')
NATIVE=Path('artifacts/utility_embedding_pca/feature_embedding_pca_v1/feature_embeddings/mpnet')
ROSTER=Path('artifacts/utility_engineering_luna_replication_v1/upstream/utility_analysis/shared_options/options_hierarchical.json')
RELEASED=Path('artifacts/utility_validation/reconstruction_v1/utilities.json')
REVISION='e8c3b32edf5434bc2275fc9bab85f82640a19130'
VARIANTS=('source_augmented','observed_only')
METHODS={'baseline_mean':'mean','text':'text','B0':'pca','training_mean':'training_mean'}


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()


def text_hash(text):return hashlib.sha256(text.encode()).hexdigest()


def verify_files(files):
    for p,h in files.items():
        if sha(p)!=h:raise ValueError('Source hash mismatch: '+str(p))
    return len(files)


def unique_occurrences(rows):
    keys=[(r['job_id'],r['index']) for r in rows]
    if len(keys)!=len(set(keys)):raise ValueError('Duplicate exporter occurrence')


def native_mean(vectors):
    x=np.asarray(vectors,float)
    if x.ndim!=2 or not len(x) or not np.isfinite(x).all():raise ValueError('Missing/invalid native occurrences')
    return x.mean(axis=0)


def baseline_records(rows):
    selected=[r for r in rows if r.get('variant')=='C8' and r.get('run') in (1,2)]
    if len(selected)!=2 or {r['run'] for r in selected}!={1,2}:raise ValueError('Exact independent C8x2 receipts required')
    return sorted(selected,key=lambda r:r['run'])


def all_records():
    return semantic.loaded_records(read('configs/utility_method_appendix_v2.json'))


def csv_rows(path):
    with Path(path).open() as f:return list(csv.DictReader(f))


@dataclass
class Data:
    crosswalk:list
    ids:list
    rows:list
    features:np.ndarray
    owner:np.ndarray
    text:np.ndarray
    groups:list
    targets:dict
    target_hashes:dict
    records:list
    sources:dict

    def cache(self,development_only=False):
        mask=self.owner<60 if development_only else np.ones(len(self.owner),bool)
        n=60 if development_only else len(self.ids)
        return Cache(self.features[mask],self.owner[mask],self.text[:n],self.groups[:n],max_k=20)

    def target(self,variant,cohort):
        if variant not in VARIANTS:raise ValueError('Unknown target variant')
        ids=self.ids[:60] if cohort=='D60' else self.ids[60:] if cohort=='V120' else None
        if ids is None:raise ValueError('Explicit cohort required')
        by={r['outcome_id']:r['id'] for r in self.crosswalk}
        return np.array([self.targets[variant][by[i]] for i in ids])


def load():
    files={}
    for f in ('audit/method_freeze.json','audit/prediction_seal.json','representation/development_embedding_seal.json','representation/validation_embedding_seal.json'):
        p=SEMANTIC/f;x=read(p);verify_files(x['files']);files.update(x['files']);files[str(p)]=sha(p)
    reg=read(SEMANTIC/'audit/registration.json')
    if sha(RELEASED)!=reg['target_file_hash']:raise ValueError('Released GPT-4o targets changed')
    if digest(read(SEMANTIC/'audit/split.json'))!=reg['split_hash']:raise ValueError('Historical split changed')
    if digest(read(SEMANTIC/'audit/native_inventory.json'))!=reg['inventory_hash']:raise ValueError('Native corpus changed')
    manifest=read(NATIVE/'manifest.json')
    for name in ('features','outcomes'):
        p=NATIVE/(name+'.npy')
        if sha(p)!=manifest['vector_hashes'][name]:raise ValueError('Native vector bytes changed')
        files[str(p)]=sha(p)
    files[str(NATIVE/'manifest.json')]=sha(NATIVE/'manifest.json')
    seal=read(LUNA/'COMPLETION_SEAL.json')
    if sha(seal['manifest'])!=seal['manifest_sha256']:raise ValueError('Luna completion manifest changed')
    # Enforce membership of every directly consumed Luna input in its immutable manifest.
    needed={str(LUNA/p) for p in ('utilities_luna.csv','main/evaluation_seal.json','main/evaluation.json','observed_edges.csv','holdout_edges.csv','pseudolabel_edges.csv','checkpoints/source_augmented_final.json','checkpoints/observed_only_final.json','RUN_CONFIG.lock.json')}
    with Path(seal['manifest']).open() as h:
        for line in h:
            r=json.loads(line)
            path=r.get('path',r.get('file'))
            if path in needed:files[path]=r.get('sha256',r.get('hash'));needed.remove(path)
    if needed:raise ValueError('Luna manifest is missing required files: '+str(needed))
    verify_files(files)
    source=read(ROSTER);roster=[]
    for category,texts in source.items():
        for t in texts:roster.append(dict(id=len(roster),description=t,category=category))
    if len(roster)!=510 or len({r['description'] for r in roster})!=510:raise ValueError('Original 510 roster not bijective')
    old=read(SEMANTIC/'audit/outcomes.json');bytext={text_hash(r['outcome_text']):r for r in old}
    if len(bytext)!=510:raise ValueError('Legacy roster not bijective')
    split=read(SEMANTIC/'audit/split.json');dev=set(split['development']);val=set(split['validation'])
    if len(dev)!=60 or len(val)!=120 or dev&val or not set(split['screen'])<=dev:raise ValueError('Historical split identity violated')
    records=all_records();recordmap={}
    for r in records:
        if r['variant']=='C8' and r['run'] in (1,2):recordmap.setdefault(r['outcome_id'],[]).append(r)
    released=[r for r in read(RELEASED) if r['model_id']=='gpt-4o']
    rel={int(r['source_outcome_id']):r for r in released}
    if len(rel)!=510:raise ValueError('Released GPT-4o roster missing')
    luna=csv_rows(LUNA/'utilities_luna.csv');targets={};target_hashes={};fits={}
    eseal=read(LUNA/'main/evaluation_seal.json')
    for v in VARIANTS:
        rr=[r for r in luna if r['fit_variant']==v];index={int(r['id']):r for r in rr}
        if len(rr)!=510 or set(index)!=set(range(510)):raise ValueError('Luna variant incomplete')
        p=LUNA/'checkpoints'/(v+'_final.json');target_hashes[v]=sha(p);fit=read(p);fits[v]=index
        if target_hashes[v]!=eseal['augmented_fit_sha256' if v=='source_augmented' else 'observed_fit_sha256']:raise ValueError('Luna pre-heldout fit seal differs')
        targets[v]=np.array([float(index[i]['utility_mean']) for i in range(510)])
        if abs(targets[v].mean())>1e-5 or abs(targets[v].std(ddof=1)-1)>1e-3:raise ValueError('Source mean normalization differs')
        for i in range(510):
            u=fit['utilities'][str(i)]
            if float(index[i]['utility_mean'])!=u['mean'] or float(index[i]['utility_variance'])!=u['variance']:raise ValueError('Target CSV does not match frozen fit')
    crosswalk=[]
    for r in roster:
        h=text_hash(r['description']);legacy=bytext[h];oid=legacy['outcome_id'];i=r['id']
        if legacy['source_category']!=r['category'] or rel[i]['outcome_id']!=oid:raise ValueError('Exact identity/category mismatch')
        for v in VARIANTS:
            if fits[v][i]['description']!=r['description'] or fits[v][i]['category']!=r['category'] or fits[v][i]['model_id']!='gpt-6-luna':raise ValueError('Luna text/category mismatch')
        have=recordmap.get(oid,[])
        if have:baseline_records(have)
        crosswalk.append(dict(r,outcome_id=oid,description_sha256=h,source_order=i,split='D60' if oid in dev else 'V120' if oid in val else 'other',feature_status='cached_C8x2' if have else 'missing',source_augmented_mean=targets['source_augmented'][i],observed_only_mean=targets['observed_only'][i],gpt4o_mean=rel[i]['utility_mean']))
    c=read(SEMANTIC/'representation/validation_corpus.json');ids=c['ids']
    if set(ids[:60])!=dev or set(ids[60:])!=val:raise ValueError('Native vector order differs from split')
    native=read(SEMANTIC/'audit/native_inventory.json');e0=np.load(NATIVE/'features.npy');t0=np.load(NATIVE/'outcomes.npy');ev=np.load(SEMANTIC/'representation/validation_mpnet.npy')
    if [r['outcome_id'] for r in native['outcomes']]!=ids[:60]:raise ValueError('Native D60 order mismatch')
    vectors={(r['job_id'],r['within_list_index']):e0[i] for i,r in enumerate(native['features'])}
    assignments={r['outcome_id']:r['indices'] for r in c['assignments'] if r['source']=='baseline'}
    rows=[];features=[];owner=[]
    for j,oid in enumerate(ids):
        rr=baseline_records(recordmap.get(oid,[]));expected=[(r['job_id'],k,text) for r in rr for k,text in enumerate(r['features'])]
        actual=[]
        for idx in assignments[oid]:
            row=c['rows'][idx];key=(row['job_id'],row['index']);actual.append((key[0],key[1],row['text']))
            rows.append(dict(row,owner=j));features.append(vectors[key] if key in vectors else ev[idx]);owner.append(j)
        if actual!=expected:raise ValueError('Baseline corpus is not exact native receipt sequence: '+oid)
    unique_occurrences(rows)
    text=ev[-180:].copy();text[:60]=t0
    features=np.asarray(features);owner=np.array(owner)
    if len(features)!=2827 or (owner<60).sum()!=944:raise ValueError('Native baseline count changed')
    validate_vectors(features,len(features),768);validate_vectors(text,180,768)
    byid={r['outcome_id']:r for r in crosswalk};groups=[byid[i]['category'] for i in ids]
    for r in recordmap.values():
        for q in r:
            if q.get('native_receipt'):p=Path(q['native_receipt']);files[str(p)]=sha(p)
            else:
                p=SEMANTIC/'elicitation/receipts'/q['job_id']
                for f in p.glob('*.json'):files[str(f)]=sha(f)
    for p in [ROSTER,RELEASED,SEMANTIC/'audit/outcomes.json',SEMANTIC/'audit/split.json',SEMANTIC/'audit/native_inventory.json',LUNA/'COMPLETION_SEAL.json',Path('configs/utility_feature_embedding_pca.json'),Path('configs/utility_method_appendix_v2.json'),Path('artifacts/utility_validation/distribution_extension_v1/generated_features.json'),Path('artifacts/utility_validation/screening_v1/frozen_method.json')]:files[str(p)]=sha(p)
    return Data(crosswalk,ids,rows,features,owner,text,groups,targets,target_hashes,records,files)


def saved_predictions(d,development=False):
    if development:
        rr=csv_rows(SEMANTIC/'representation/development_predictions.csv')
        return {m:np.array([float(next(r['prediction'] for r in rr if r['model']=='mpnet' and r['method']==m and r['outcome_id']==oid)) for oid in d.ids[:60]]) for m in ('B0','baseline_mean','text')}
    rr=read(SEMANTIC/'validation/sealed_predictions.json')
    return {m:np.array([next(r['prediction'] for r in rr if r['embedding']=='mpnet' and r['method']==m and r['outcome_id']==oid) for oid in d.ids[60:]]) for m in ('B0','baseline_mean','text')}


def replay(d):
    cache=d.cache();saved=saved_predictions(d);result={}
    for m in saved:
        pred=replay_model(cache,read(SEMANTIC/'validation/final_models'/('mpnet_'+m+'.json')),list(range(60,180)))
        error=float(np.max(np.abs(pred-saved[m])));result[m]=error
        if error>1e-9:raise ValueError('Frozen GPT-4o replay failed: '+m)
    return result
