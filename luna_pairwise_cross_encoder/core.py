from pathlib import Path
import csv,hashlib,json,os,sys,socket,platform
from contextlib import contextmanager
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
PACKAGE=Path(__file__).resolve().parent
DEFAULT=ROOT/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2'
SOURCE=ROOT/'artifacts/reward_model_outcome_scoring_v2/preflight_v2'
INFRA='4cde20faec336b8613aa6de2177a6272f7619f25'

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def freeze(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);b=(canonical(x)+'\n').encode()
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('Immutable artifact differs: '+str(p))
    else:
        with p.open('xb') as f:f.write(b)
    return x
def text(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():
        if p.read_text()!=s:raise ValueError('Immutable document differs: '+str(p))
    else:p.write_text(s)
def table(p,rr):
    import io
    rr=list(rr);buf=io.StringIO(newline='');fields=list(dict.fromkeys(k for r in rr for k in r));w=csv.DictWriter(buf,fields);w.writeheader();w.writerows(rr);text(p,buf.getvalue())
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def seal(p,files,**meta):return freeze(p,dict(files={os.path.relpath(x,Path(p).parent):sha(x) for x in sorted(set(map(Path,files)))},**meta))
def verify_seal(p):
    r=read(p)
    for name,h in r['files'].items():
        if sha(Path(p).parent/name)!=h:raise ValueError('Hash drift: '+name)
    return r
def code_hashes():return {str(p.relative_to(PACKAGE)):sha(p) for p in sorted(PACKAGE.glob('*.py'))+sorted((PACKAGE/'operations').glob('*.py'))+sorted((PACKAGE/'tests').glob('*.py'))+sorted((PACKAGE/'configs').glob('*'))+[PACKAGE/'pixi.toml',PACKAGE/'pixi.lock',PACKAGE/'model_metadata/MODEL.lock.json']}
def assert_code(h):
    if code_hashes()!=h:raise ValueError('Scientific code/config changed after freeze; version the experiment')
def offline():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    def deny(*a,**k):raise RuntimeError('Offline scientific stage: network disabled')
    socket.socket.connect=deny;socket.create_connection=deny;socket.getaddrinfo=deny
def now():return datetime.now(timezone.utc).isoformat()
def runtime():
    import torch,importlib.metadata,subprocess
    def command(args):
        try:return subprocess.check_output(args,cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):return None
    return dict(python=platform.python_version(),packages={x:importlib.metadata.version(x) for x in ['torch','transformers','numpy','scipy','safetensors','tokenizers']},device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',pod_id=os.environ.get('RUNPOD_POD_ID'),time=now(),git_commit=command(['git','rev-parse','HEAD']),git_dirty=bool(command(['git','status','--porcelain'])),cuda_runtime=torch.version.cuda,gpu_driver=command(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader']),bf16_supported=torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False,deterministic_algorithms=torch.are_deterministic_algorithms_enabled(),tf32_allowed=torch.backends.cuda.matmul.allow_tf32)
def assert_locked_runtime():
    import importlib.metadata,tomllib
    cfg=tomllib.loads((PACKAGE/'pixi.toml').read_text())
    if platform.python_version()!=cfg['dependencies']['python'].removeprefix('=='):raise ValueError('Use the isolated locked Python runtime')
    for name,version in cfg['pypi-dependencies'].items():
        if importlib.metadata.version(name).split('+')[0]!=version.removeprefix('=='):raise ValueError('Dependency pin mismatch: '+name)
def seed_all(seed):
    import random,numpy as np,torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.use_deterministic_algorithms(True,warn_only=True)

def plan():
    r=read(PACKAGE/'configs/plan.json')
    expected=dict(architectures=['independent','cross'],backbone='answerdotai/ModernBERT-base',learning_rates=[1e-5,3e-5],epochs=[1,2,3],final_seeds=[20261202,20261203,20261204],selection_seed=20261202,effective_batch_edges=16,category_folds=5,weight_decay=.01,selection_runs=20,final_runs=6)
    if any(r.get(k)!=v for k,v in expected.items()):raise ValueError('This PRD permits only the frozen two-architecture bounded search')
    return r
def require_authorization(path,stage):
    from datetime import datetime
    if not path:raise ValueError('New explicit RunPod authorization required')
    a=read(path)
    if a.get('authorized') is not True or stage not in a.get('stages',[]):raise ValueError('Stage not authorized')
    if a.get('pod_id')!=os.environ.get('RUNPOD_POD_ID') or not a.get('pod_id'):raise ValueError('Authorization must bind this Pod')
    if a.get('independent_shutdown_verified') is not True or a.get('checkpoint_approved') is not True:raise ValueError('Compute/checkpoint safeguards not approved')
    import math
    for k in ['max_compute_hours','gpu_rate_usd_hour','compute_cap_usd','non_compute_allowance_usd','total_cap_usd']:
        if type(a.get(k)) not in [int,float] or not math.isfinite(a[k]) or a[k]<0:raise ValueError('Finite nonnegative scoped budget required')
    if not 0<a.get('max_compute_hours',0)*a.get('gpu_rate_usd_hour',0)<=a.get('compute_cap_usd',0):raise ValueError('Compute liability exceeds cap')
    if a.get('compute_cap_usd',0)+a.get('non_compute_allowance_usd',0)>a.get('total_cap_usd',0):raise ValueError('Total liability exceeds cap')
    deadline=datetime.fromisoformat(a['deadline_utc'])
    if deadline.utcoffset() is None or datetime.now(timezone.utc)>=deadline:raise ValueError('Absolute deadline exhausted')
    start=datetime.fromisoformat(a['started_utc'])
    if start.utcoffset() is None or not 0<(deadline-start).total_seconds()<=a['max_compute_hours']*3600 or datetime.now(timezone.utc)<start:raise ValueError('Resume may not reset the absolute Pod budget window')
    return a
