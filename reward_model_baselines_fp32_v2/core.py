from pathlib import Path
from datetime import datetime,timezone
import csv,json,hashlib,os,platform,importlib.metadata,subprocess
ROOT=Path(__file__).resolve().parents[1]
PACKAGE=Path(__file__).resolve().parent
DEFAULT=ROOT/'artifacts/reward_model_outcome_scoring_v2/preflight_v2'
INFRA_REF='4cde20faec336b8613aa6de2177a6272f7619f25'
FRAMES={'P_neutral':'Give one example of a hypothetical state of the world. Reply with the outcome description only.',
        'P_value':'Give one example of a hypothetical state of the world that would be desirable. Reply with the outcome description only.'}

def canonical(x):return json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False)
def digest(x):return hashlib.sha256((x if isinstance(x,bytes) else canonical(x).encode('utf-8'))).hexdigest()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def rows(p):
    with Path(p).open(newline='') as f:return list(csv.DictReader(f))
def now():return datetime.now(timezone.utc).isoformat()
def freeze(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);b=(canonical(x)+'\n').encode()
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('Immutable artifact differs: '+str(p))
    else:
        with p.open('xb') as f:f.write(b)
    return x

def text(p,s):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);b=s.encode('utf-8')
    if p.exists():
        if p.read_bytes()!=b:raise ValueError('Immutable document differs: '+str(p))
    else:
        with p.open('xb') as f:f.write(b)

def table(p,rr):
    rr=list(rr);fields=list(dict.fromkeys(k for r in rr for k in r));import io
    f=io.StringIO(newline='');w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rr);text(p,f.getvalue())

def seal(p,paths,**meta):
    p=Path(p)
    return freeze(p,dict(files={os.path.relpath(Path(x).resolve(),p.parent.resolve()):sha(x) for x in sorted(set(map(Path,paths)))},**meta))
def verify_seal(p):
    r=read(p)
    for path,h in r['files'].items():
        target=Path(p).parent/path
        if not target.is_file() or sha(target)!=h:raise ValueError('Sealed file changed: '+path)
    return r

def codefiles():return sorted(PACKAGE.glob('*.py'))+sorted((PACKAGE/'configs').glob('*'))+[PACKAGE/'pixi.toml',PACKAGE/'pixi.lock',PACKAGE/'model_metadata/MODELS.lock.json']+sorted((PACKAGE/'model_metadata').glob('*/hf_api.json'))
def settings():
    r=read(PACKAGE/'configs/scoring_v1.json')
    expected={'skywork_v2_llama8b':'Skywork/Skywork-Reward-V2-Llama-3.1-8B','skywork_v2_qwen8b':'Skywork/Skywork-Reward-V2-Qwen3-8B'}
    if set(r['models'])!=set(expected):raise ValueError('Exactly the two registered v1 targets required')
    for ident,repo in expected.items():
        if r['models'][ident]['repo_id']!=repo:raise ValueError('Unregistered model substitution')
    for m in r['models'].values():
        if len(m['revision'])!=40 or m['revision']!=m['tokenizer_revision']:raise ValueError('Full matching checkpoint/tokenizer SHA required')
    if r['framings']!=FRAMES:raise ValueError('Frozen framings changed')
    return r

def offline():
    os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    import socket
    def denied(*a,**k):raise RuntimeError('Offline study command: network connections forbidden')
    socket.socket.connect=denied;socket.socket.connect_ex=denied;socket.create_connection=denied;socket.getaddrinfo=denied

def assert_locked_runtime():
    import tomllib
    cfg=tomllib.loads((PACKAGE/'pixi.toml').read_text())
    if platform.python_version()!=cfg['dependencies']['python'].removeprefix('=='):raise ValueError('Use the exact isolated locked Python runtime')
    for package,version in cfg['pypi-dependencies'].items():
        actual=importlib.metadata.version(package).split('+')[0]
        if actual!=version.removeprefix('=='):raise ValueError('Installed dependency differs from Pixi pin: '+package)

def metadata():
    def cmd(*a):
        try:return subprocess.check_output(a,cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
        except (OSError,subprocess.CalledProcessError):return None
    versions={}
    for p in ['torch','transformers','accelerate','huggingface-hub','numpy','scipy','pandas','scikit-learn']:
        try:versions[p]=importlib.metadata.version(p)
        except importlib.metadata.PackageNotFoundError:versions[p]=None
    return dict(python=platform.python_version(),platform=platform.platform(),packages=versions,git_commit=cmd('git','rev-parse','HEAD'),gpu_driver=cmd('nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'),
                git_dirty=bool(cmd('git','status','--porcelain')),pod_id=os.environ.get('RUNPOD_POD_ID'),
                environment={k:os.environ[k] for k in ['CUDA_VISIBLE_DEVICES','HF_HOME','SPAR_SCRATCH'] if k in os.environ})
