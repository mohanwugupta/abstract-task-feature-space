"""Deterministic offline inference; no provider or preference-label access."""
import numpy as np
from feature_space_pilot.utility_validation.analysis import predict_ridge


def validate_features(value):
    if not isinstance(value,dict) or set(value)!={'outcome_id','features'} or not isinstance(value['outcome_id'],str) or not isinstance(value['features'],list) or len(value['features'])>8:raise ValueError('Expected strict C8 structured response')
    out=[]
    for r in value['features']:
        if not isinstance(r,dict) or set(r)!={'proposition'} or not isinstance(r['proposition'],str) or not r['proposition'].strip():raise ValueError('Expected atomic nonempty proposition objects')
        out.append(r['proposition'])
    return out


def score_vectors(model,features,owner,text):
    e=np.asarray(features,float);owner=np.asarray(owner,int);text=np.asarray(text,float)
    if e.ndim!=2 or text.ndim!=2 or e.shape[1]!=text.shape[1] or len(e)!=len(owner) or not np.isfinite(e).all() or not np.isfinite(text).all():raise ValueError('Invalid vector inputs')
    if (owner<0).any() or (owner>=len(text)).any():raise ValueError('Unknown vector owner')
    mode=model['mode'];mean=np.zeros_like(text)
    for i in range(len(text)):
        mask=owner==i;mean[i]=e[mask].mean(0) if mask.any() else text[i]
    if mode=='mean':x=mean
    elif mode=='text':x=text
    elif mode=='pca':x=(mean-np.asarray(model['pca']['mean']))@np.asarray(model['pca']['axes'])[:model['k']].T
    elif mode=='training_mean':return np.repeat(model['intercept'],len(text))
    else:raise ValueError('Unsupported representation')
    return predict_ridge(model['ridge'],x)


def encode_local(texts,bundle):
    """Pinned local-only encoder in the existing isolated dependency environment."""
    from pathlib import Path
    import tempfile,subprocess,os
    from utility_engineering_replication.common import read,freeze
    from .inputs import verify_files,sha
    bundle=Path(bundle);contract=read(bundle/'inference_contract.json')
    verify_files(contract['encoder_files'])
    # No download or API fallback. Existing worker hardcodes the historical pinned config.
    verify_files(contract['implementation_files'])
    with tempfile.TemporaryDirectory(prefix='luna-offline-') as tmp:
        inp=Path(tmp)/'input.json';out=Path(tmp)/'vectors.npy'
        freeze(inp,[dict(id=str(i),text=t) for i,t in enumerate(texts)])
        env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
        subprocess.run([contract['inference_python'],'-m','feature_space_pilot.utility_validation.method_appendix.worker','encode',str(inp),str(out),'--model','mpnet'],env=env,check=True)
        return np.load(out)


def predict_outcomes(outcomes,bundle,*,model_name='source_augmented_baseline_mean',comparison_set=None):
    """Score supplied descriptions+C8x2; optional comparison set defines descending ranks.

    No feature generation, preference API, label lookup, or unsupported-input imputation.
    Both lists empty is an explicit text-vector fallback; a missing list is an error.
    """
    from pathlib import Path
    from scipy.stats import rankdata
    from utility_engineering_replication.common import read
    bundle=Path(bundle)
    if '/' in model_name or '\\' in model_name:raise ValueError('Unsupported model name')
    path=bundle/'models'/(model_name+'.json')
    if not path.exists():path=bundle/(model_name+'.json')
    # Production bundle readouts must match the pre-heldout model seal before use.
    if (bundle/'FINAL_MODEL_SEAL.json').exists():
        from .inputs import sha
        files=read(bundle/'FINAL_MODEL_SEAL.json')['files']
        if str(path) not in files or sha(path)!=files[str(path)]:raise ValueError('Model hash differs from final seal')
    model=read(path);allrows=list(outcomes)+(list(comparison_set) if comparison_set is not None else [])
    if not allrows:raise ValueError('At least one outcome required')
    descriptions=[];texts=[];owners=[];flags=[]
    for i,r in enumerate(allrows):
        if set(r)!={'description','generations'} or not isinstance(r['description'],str) or not r['description'].strip() or not isinstance(r['generations'],list) or len(r['generations'])!=2:raise ValueError('Description plus exactly two strict independent C8 generations required')
        a,b=r['generations']
        fa=validate_features(a);fb=validate_features(b)
        if a['outcome_id']!=b['outcome_id']:raise ValueError('Independent lists must share outcome ID')
        features=fa+fb;descriptions.append(r['description']);flags.append(len(features)==0)
        texts.extend(features);owners.extend([i]*len(features))
    vectors=encode_local(descriptions+texts,bundle);n=len(allrows)
    pred=score_vectors(model,vectors[n:],owners,vectors[:n]);ranks=rankdata(-pred,method='min') if comparison_set is not None else None
    return [dict(utility_score=float(pred[i]),rank=int(ranks[i]) if ranks is not None else None,fallback=flags[i],flags=['empty_C8x2_text_fallback'] if flags[i] else [],score_scope='Frozen source-fit normalized Gaussian-mean readout; no choice-probability interpretation') for i in range(len(outcomes))]
