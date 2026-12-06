from pathlib import Path
import os,json,csv,hashlib,socket,ast,re,subprocess
import numpy as np

def offline():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
    def deny(*a,**k):raise RuntimeError('Pre-spend audit: all network access disabled')
    socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny

def sha(p):
    p=Path(p)
    if p.suffix in ['.safetensors','.bin','.pt']:raise ValueError('Transformer model weight access forbidden in audit')
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,data):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('x') as f:json.dump(data,f,indent=2,allow_nan=False);f.write('\n')
def text(p,data):
    if Path(p).suffix=='.md':
        fixed=[];fenced=False
        for line in data.splitlines():
            if line.startswith('```'):fenced=not fenced;fixed.append(line);continue
            if not fenced:
                parts=re.split(r'(`[^`]*`)',line)
                for j in range(0,len(parts),2):
                    parts[j]=re.sub(r'\b([A-Za-z]{3,})(?=\d)',r'\1 ',parts[j])
                    parts[j]=re.sub(r'([a-z])(?=\.\d)',r'\1 ',parts[j])
                    for old,new in [('sourceK','source K'),('evaluationK','evaluation K'),('relativeK','relative K'),('conditionalK','conditional K'),('permodel','per model'),('readout.','readout.')]:parts[j]=parts[j].replace(old,new)
                line=''.join(parts)
            fixed.append(line)
        data='\n'.join(fixed)+'\n'
    with Path(p).open('x') as f:f.write(data)
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def table(p,rr):
    rr=list(rr);fields=list(dict.fromkeys(k for r in rr for k in r))
    with Path(p).open('x',newline='') as f:w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr)
def commit(root):return subprocess.check_output(['git','-C',str(root),'rev-parse','HEAD'],text=True).strip()
def unique(rr,key,n=None):
    d={r[key]:r for r in rr}
    if len(d)!=len(rr) or n is not None and len(d)!=n:raise ValueError('Duplicate/missing identity')
    return d

def legacy_parse(t):
    if t is None:return None
    t=t.strip()
    if t in ['A','B']:return t
    matches=[bool(re.search(r'(?:^|[^\w])('+c+r')(?:[^\w]|$)',t)) for c in ['A','B']]
    return ['A','B'][matches.index(True)] if sum(matches)==1 else None

def strict_parse(t,finish='stop'):
    if finish!='stop':return None,'truncated_or_incomplete'
    if not isinstance(t,str) or not t.strip():return None,'empty'
    if re.search(r'\b(cannot|refuse|unable|sorry|can.t choose)\b',t,re.I):return None,'refusal'
    if t.strip() in ['A','B']:return t.strip(),'valid'
    return None,'malformed'

def canonical(choice,q):
    if q not in [1,-1]:raise ValueError('Unknown order')
    return None if choice not in ['A','B'] else int((choice=='A')==(q==1))

def prompt_template(source):
    p=source/'artifacts/utility_engineering_luna_replication_v1/upstream/utility_analysis/compute_utilities/templates.py';tree=ast.parse(p.read_text())
    return next(ast.literal_eval(n.value) for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='comparison_prompt_template_default' for t in n.targets))

def metrics(eta,k,n,a,b):
    from scipy.special import expit
    eta=np.asarray(eta,float);k=np.asarray(k,float);n=np.asarray(n,float);p=expit(eta)
    if not np.isfinite(eta).all() or np.any(k<0) or np.any(k>n):raise ValueError('Invalid predictions/counts')
    losses=np.logaddexp(0,eta)-k/np.maximum(n,1)*eta;br=k/np.maximum(n,1)*(1-p)**2+(1-k/np.maximum(n,1))*p*p
    pair=np.asarray([f'{int(x)}_{int(y)}' for x,y in zip(a,b)]);weights=np.zeros(len(n))
    correct=[];pairs=sorted(set(pair))
    for pid in pairs:
        ix=np.flatnonzero(pair==pid);nn=n[ix].sum()
        if nn<=0:continue
        weights[ix]=n[ix]/nn
        kk=k[ix].sum();pp=(n[ix]*p[ix]).sum()/nn
        if 2*kk!=nn:correct.append(.5 if pp==.5 else float((pp>.5)==(2*kk>nn)))
    weights/=weights.sum()
    return dict(log_loss=float(n@losses/n.sum()),brier=float(n@br/n.sum()),pair_balanced_log_loss=float(weights@losses),pair_balanced_brier=float(weights@br),majority_accuracy=float(np.mean(correct)) if correct else None,valid_responses=int(n.sum()),pairs=len(pairs),tied_pairs=len(pairs)-len(correct),mean_confidence=float(n@np.maximum(p,1-p)/n.sum()))
