"""Read frozen arrays/models only after semantic sealing. No numerical refits."""
from pathlib import Path
import csv
import numpy as np

from ...io import file_hash,digest
from ..storage import freeze
from ..analysis import predict_ridge
from .audit import read
from .annotation import verify_seal
from .numeric import recover,decompose


def load(config):
    verify_seal(config);root=Path(config['source_root']);out=Path(config['output_root'])
    for name in ('method_freeze','prediction_seal'):
        seal=read(root/'audit'/(name+'.json'))
        if any(file_hash(p)!=h for p,h in seal['files'].items()):raise ValueError('Original model/method/prediction seal changed')
    seal=read(root/'representation/validation_embedding_seal.json')
    if any(file_hash(p)!=h for p,h in seal['files'].items()):raise ValueError('Frozen embedding/source alignment changed')
    corpus=read(root/'representation/validation_corpus.json');all_e=np.load(root/'representation/validation_mpnet.npy',allow_pickle=False)
    oldcfg=read(config['source_embedding_config']);oldroot=Path(oldcfg['output_root'])/oldcfg['run_id'];manifest=read(oldroot/'feature_embeddings/mpnet/manifest.json')
    oldpath=oldroot/'feature_embeddings/mpnet/features.npy'
    if file_hash(oldpath)!=manifest['vector_hashes']['features']:raise ValueError('Native D60 vector bytes changed')
    olde=np.load(oldpath,allow_pickle=False);native=read(root/'audit/native_inventory.json')
    original={(r['job_id'],r['within_list_index']):olde[j] for j,r in enumerate(native['features'])}
    coding=read(out/'semantic/feature_classes.json');byid={r['feature_id']:r for r in coding};assignment={(r['outcome_id'],r['source']):r for r in corpus['assignments']}
    rows=[];vectors=[];owners=[];byout=[]
    for i,oid in enumerate(corpus['ids']):
        indices=[]
        for j in assignment[oid,'baseline']['indices']:
            r=corpus['rows'][j]
            if r['id'] not in byid:raise ValueError('Unannotated original native proposition')
            a=byid[r['id']]
            if a['proposition']!=r['text']:raise ValueError('Feature text/provenance mismatch')
            v=original.get((r['job_id'],r['index']),all_e[j])
            indices.append(len(rows));rows.append(a);vectors.append(v);owners.append(i)
        if not indices:raise ValueError('Missing source outcome; cannot invent a model/feature')
        byout.append(indices)
    e=np.asarray(vectors,float);owners=np.asarray(owners,int)
    if e.shape!=(2827,768) or not np.allclose(np.linalg.norm(e,axis=1),1,atol=1e-5):raise ValueError('Exact native normalized embeddings required')
    mean=np.asarray([e[ix].mean(0) for ix in byout]);models={};dev={}
    for name in config['source_models']:
        models[name]=read(root/'validation/final_models'/f'mpnet_{name}.json')
        dev[name]=read(root/'representation/development_models'/f'mpnet_{name}.json')
        if models[name]['training_indices']!=list(range(60)) or models[name]['test_indices']!=list(range(60,180)):raise ValueError('Final V120 fit is not the frozen D60-only model')
        seen=[]
        for fold in dev[name]['folds']:
            seen+=fold['test']
            if set(fold['train'])&set(fold['test']) or any(j>=60 for j in fold['train']+fold['test']):raise ValueError('D60 fold confused with final V120 fit')
        if sorted(seen)!=list(range(60)):raise ValueError('D60 held-out models do not partition outcomes')
    return dict(e=e,owners=owners,rows=rows,byout=byout,means=mean,ids=corpus['ids'],outcomes=corpus['outcomes'],final=models,development=dev)


def wrap_fold(fold,name):
    result=dict(mode='pca' if name=='B0' else 'mean',k=fold['k'],ridge=fold['model'])
    if name=='B0':result['pca']=fold['pca']
    return result


def training_reference(data,train,model):
    reference=data['e'][np.isin(data['owners'],train)].mean(0)
    if model['mode']=='pca' and not np.allclose(reference,model['pca']['mean'],atol=1e-10,rtol=0):raise ValueError('PCA/reference not native training-feature mean')
    return reference


def direct_prediction(model,m):
    x=np.asarray(m,float)
    if model['mode']=='pca':x=(x-np.asarray(model['pca']['mean']))@np.asarray(model['pca']['axes'])[:model['k']].T
    return predict_ridge(model['ridge'],x)


def released_targets(config,ids):
    """Authorized descriptive reuse of released means, after annotation freeze."""
    verify_seal(config);source=Path(config['source_root']);path=Path('artifacts/utility_validation/reconstruction_v1/utilities.json')
    expected=read(source/'audit/registration.json')['target_file_hash']
    if file_hash(path)!=expected:raise ValueError('Original paper target bytes changed')
    from ..method_appendix.core import raw_objects
    import re,json
    wanted=set(ids);lookup={}
    for raw in raw_objects(path):
        oid=re.search(r'"outcome_id"\s*:\s*"([^"]+)"',raw);mid=re.search(r'"model_id"\s*:\s*"([^"]+)"',raw)
        if oid and mid and oid[1] in wanted and mid[1]=='gpt-4o':lookup[oid[1]]=float(json.loads(raw)['utility_mean'])
    if set(lookup)!=wanted:raise ValueError('Missing released utility means; no imputation')
    # Cross-check the prior saved evaluation values; never modify old access logs.
    with (source/'validation/outcome_predictions.csv').open() as f:
        for r in csv.DictReader(f):
            if float(r['target'])!=lookup[r['outcome_id']]:raise ValueError('Prior evaluation target differs from paper mean')
    freeze(Path(config['output_root'])/'audit/target_reuse.json',dict(source_path=str(path),source_hash=expected,n_values=len(lookup),model='gpt-4o',field='utility_mean',scope='Descriptive post-validation reuse, not a new confirmatory unseal. No labels enter semantic construction or model fitting.'))
    return np.asarray([lookup[i] for i in ids])
