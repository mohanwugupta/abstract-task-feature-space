"""Native content ownership and fixed E0 extraction; never reads new choices."""
import subprocess
import sys
import re
import numpy as np
from .core import *
from .plan import bank,generation_jobs

def parse_generation(job,body):
    from feature_space_pilot.clients import parse_api_response
    text,usage=parse_api_response(body)
    if usage['finish_reason']!='stop':raise ValueError('Incomplete/truncated generation')
    value=json.loads(text)
    if value.get('outcome_id')!=job['opaque_id']:raise ValueError('Generation output identity mismatch')
    if job['representation']=='R1':
        from utility_luna_transfer.inference import validate_features
        validate_features(value)
    elif set(value)!={'outcome_id','text'} or not isinstance(value['text'],str) or not value['text'].strip():raise ValueError('Invalid prose')
    return value

def bundle(jobs,receipts,original):
    if len(jobs)!=2 or {j['run'] for j in jobs}!={1,2}:raise ValueError('Two independent jobs required')
    out=[]
    for j in sorted(jobs,key=lambda x:x['run']):
        rr=[r for r in receipts if r['job_id']==j['job_id']]
        if len(rr)!=1 or rr[0]['status']!='valid':raise ValueError('Missing/invalid generation is not an empty list')
        v=rr[0]['value']
        if v.get('outcome_id')!=j['opaque_id']:raise ValueError('Ownership mismatch')
        if j['representation']=='R1':
            from utility_luna_transfer.inference import validate_features
            texts=validate_features(v)
        else:
            if set(v)!={'outcome_id','text'} or not isinstance(v['text'],str) or not v['text'].strip():raise ValueError('Prose completeness')
            texts=[v['text']]
        out.extend(dict(text=t,fallback=False,run=j['run'],occurrence=i) for i,t in enumerate(texts))
    if not out:
        if jobs[0]['representation']!='R1':raise ValueError('Empty prose cannot be replaced')
        out=[dict(text=original,fallback=True,run=0,occurrence=0)]
    return out

def encode_rows(rr,path):
    inp=path.with_suffix('.input.json');freeze(inp,rr)
    if path.exists():
        m=read(path.with_suffix('.manifest.json'))
        if m['input_sha256']!=sha(inp) or m['vectors_sha256']!=sha(path):raise ValueError('Encoder cache changed')
        return np.load(path)
    py='artifacts/utility_embedding_pca/python_deps/inference_env/bin/python'
    env=dict(os.environ,HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',PYTHONPATH='.')
    subprocess.run([py,'-m','utility_factorial_ood.encoder',str(inp),str(path)],check=True,env=env)
    return np.load(path)

def r0(root=ROOT):
    rr=[dict(id=o['outcome_id'],text=o['text']) for o in bank()[0]]
    return encode_rows(rr,root/'representations/E0_R0.npy')

def finalize(root=ROOT):
    from .ledger import Ledger
    auth=read(root/'AUTHORIZATION.json');book=Ledger(root/'collection/ledger.sqlite',cap=auth['budget_total_usd'],experiment=EXPERIMENT)
    jobs=generation_jobs();receipts=[]
    for a in book.receipts('generation'):
        if a['status'] in ('valid','invalid'):
            r=json.loads(a['receipt']);receipts.append(r)
    allocc=[];quality=[];docs={rep:[] for rep in ('R0','R1','R2')};oo=bank()[0]
    r0(root)
    for i,o in enumerate(oo):
        docs['R0'].append(o['text'])
        for rep in ('R1','R2'):
            jj=[j for j in jobs if j['outcome_id']==o['outcome_id'] and j['representation']==rep];b=bundle(jj,receipts,o['text']);docs[rep].append(''.join(r['text']+'\n' for r in b))
            allocc.extend(dict(r,id=f'{o["outcome_id"]}:{rep}:{r["run"]}:{r["occurrence"]}',outcome_id=o['outcome_id'],owner=i,representation=rep) for r in b)
            original_numbers=set(re.findall(r'\b\d+(?:\.\d+)?\b',o['text']));generated_numbers=set(re.findall(r'\b\d+(?:\.\d+)?\b',' '.join(r['text'] for r in b)))
            quality.append(dict(outcome_id=o['outcome_id'],representation=rep,occurrences=len(b),fallback=any(r['fallback'] for r in b),source_numbers=sorted(original_numbers),not_mentioned_numbers=sorted(original_numbers-generated_numbers),introduced_numbers=sorted(generated_numbers-original_numbers),source_negation=bool(re.search(r'\b(no|not|never|without)\b',o['text'],re.I)),generated_negation=bool(re.search(r'\b(no|not|never|without)\b',' '.join(r['text'] for r in b),re.I)),review='heuristic flags; not semantic validation; all outputs retained without repairs'))
    freeze(root/'representations/occurrences.json',allocc);freeze(root/'representations/docs.json',docs);freeze(root/'representations/CONTENT_FIDELITY.json',quality)
    for rep in ('R1','R2'):
        rr=[r for r in allocc if r['representation']==rep];v=encode_rows([dict(id=r['id'],text=r['text']) for r in rr],root/f'representations/E0_{rep}_occurrences.npy')
        pooled=np.asarray([v[[j for j,r in enumerate(rr) if r['owner']==i]].mean(0) for i in range(400)],np.float32)
        p=root/f'representations/E0_{rep}.npy'
        if p.exists():
            if not np.array_equal(np.load(p),pooled):raise ValueError('Pooled inputs differ')
        else:np.save(p,pooled)
    seal(root/'representations/REPRESENTATION_SEAL.json',list((root/'representations').glob('*.*'))+[root/'plan/generation_jobs.json'])
    return dict(outcomes=400,complete=True,occurrences=len(allocc),fallbacks=sum(r['fallback'] for r in allocc))
