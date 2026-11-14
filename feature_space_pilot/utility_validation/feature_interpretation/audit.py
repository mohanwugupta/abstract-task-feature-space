"""Preserve historical bytes and construct a label-free native corpus."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

from ...io import file_hash,digest
from ..storage import freeze


def read(path):return json.loads(Path(path).read_text())


def table(path,rows,fields=None):
    rows=list(rows);p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    if not rows and not fields:raise ValueError('Empty table requires explicit columns')
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields or list(rows[0]));w.writeheader()
        for r in rows:w.writerow({k:json.dumps(v,sort_keys=True) if isinstance(v,(list,dict)) else v for k,v in r.items()})


def audit(config):
    out=Path(config['output_root']);source=Path(config['source_root'])
    for name in ('audit','semantic','contributions','classes','topic','figures','report','verification'):(out/name).mkdir(parents=True,exist_ok=True)
    if (out/'audit/preservation.json').exists():
        verify(config);return read(out/'audit/inventory.json')
    prior={};own=Path(__file__).parent.resolve()
    for root in map(Path,['docs','configs','feature_space_pilot','tests','scripts','data/utility_validation','artifacts/utility_method_appendix_v2','artifacts/utility_validation','artifacts/utility_actor_role','artifacts/utility_semantic_directionality','artifacts/utility_feature_preference_validation','artifacts/utility_embedding_pca/feature_embedding_pca_v1']):
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and own not in p.resolve().parents and 'feature_interpretation' not in str(p):prior[str(p)]=file_hash(p)
    for p in [Path('README.md'),*Path('artifacts').rglob('*budget*.jsonl')]:
        if out.resolve() not in p.resolve().parents and p.is_file():prior[str(p)]=file_hash(p)
    freeze(out/'audit/preservation.json',prior)
    freeze(out/'audit/config.json',config)
    outcomes={r['outcome_id']:r for r in read(source/'audit/outcomes.json')}
    allowed=['cohort','outcome_id','feature_id','proposition','job_id','run','index','cluster','kind','support','signature','evidence','guard']
    features=[]
    with (source/'semantic_review/all_annotated_features.csv').open() as f:
        for r in csv.DictReader(f):
            if r['arm']!=config['source_arm']:continue
            clean={k:r[k] for k in allowed};clean['source_category']=outcomes[r['outcome_id']]['source_category'];clean['outcome_text']=outcomes[r['outcome_id']]['outcome_text'];features.append(clean)
    if len({r['feature_id'] for r in features})!=len(features):raise ValueError('Duplicate exporter records')
    counts=Counter(r['cohort'] for r in features)
    if counts!={'D60':944,'V120':1883}:raise ValueError('Frozen original-proposition inventory changed')
    freeze(out/'semantic/blind_corpus.json',features)
    words=Counter(w for r in features for w in re.findall(r'[a-z]{4,}',r['proposition'].casefold()))
    table(out/'semantic/corpus_vocabulary.csv',[dict(word=w,occurrences=n) for w,n in words.most_common()])
    sample=sorted(features,key=lambda r:digest([config['seed'],r['feature_id']]))[:80]
    table(out/'semantic/blind_development_examples.csv',sample)
    inventory=dict(n_features=len(features),counts=dict(counts),n_outcomes=len(outcomes_used:={r['outcome_id'] for r in features}),n_native_jobs=len({r['job_id'] for r in features}),n_prior_files=len(prior),blind_corpus_hash=digest(features),source_models=['B0','baseline_mean'],api_calls=0,source_scope='Only C8x2 sentences actually used by both frozen models; deeper protocols preserved but excluded from these attributions',targets_read=False,coefficients_read=False)
    freeze(out/'audit/inventory.json',inventory)
    return inventory


def verify(config):
    prior=read(Path(config['output_root'])/'audit/preservation.json')
    changed=[p for p,h in prior.items() if file_hash(p)!=h]
    if changed:raise ValueError('Prior analysis/source changed: '+str(changed[:5]))
    return dict(unchanged=True,files=len(prior),api_calls=0)


def provenance(config):
    root=Path(config['source_root']);out=Path(config['output_root']);native=read(root/'audit/native_inventory.json')
    old={(r['job_id'],r['within_list_index']):r['source_raw_path'] for r in native['features']};rows=[]
    for r in read(out/'semantic/blind_corpus.json'):
        key=(r['job_id'],int(r['index']))
        if key in old:p=Path(old[key]);kind='original D60 native receipt'
        else:
            response=read(root/'elicitation/receipts'/r['job_id']/'result.json');p=root/'elicitation/receipts'/r['job_id']/('response_'+str(response['attempt'])+'.json');kind='original V120 generation response'
        rows.append(dict(feature_id=r['feature_id'],job_id=r['job_id'],generation_run=r['run'],within_list_index=r['index'],outcome_id=r['outcome_id'],source_raw_path=str(p),source_raw_hash=file_hash(p),receipt_kind=kind))
    table(out/'audit/native_feature_receipt_crosswalk.csv',rows)
    return len(rows)
