"""Read-only integrity checks and deterministic job planning; no GPU client."""
from pathlib import Path
from collections import Counter
from .core import *

def plan(prepared,out):
    from .score_outcomes import cache_key
    prepared,out=map(Path,[prepared,out]);verify_seal(prepared/'DATA_SEAL.json');cfg=settings()
    rr=read(prepared/'OUTCOME_ROSTER.json')['rows'];pilot=set(read(prepared/'PILOT_ROSTER.json')['outcome_ids']);jobs=[]
    for mid in cfg['models']:
        for frame in FRAMES:
            for r in rr:jobs.append(dict(model_id=mid,framing_id=frame,outcome_id=r['outcome_id'],text_sha256=r['text_sha256'],cache_key=cache_key(cfg,mid,frame,r),pilot=r['outcome_id'] in pilot,source_partition=r['source_partition']))
    result=dict(logical_full_scores=len(jobs),logical_pilot_scores=sum(r['pilot'] for r in jobs),physical_full_scores=len({r['cache_key'] for r in jobs}),new_preferences=0,paid_calls=0,dispatches=0,run_status='PLAN_ONLY',gpu_check_passes=3,pilot_scalar_checks=240,canonical_pilot_scores_reused_in_full=True)
    if (result['logical_full_scores'],result['logical_pilot_scores'])!=(3640,80):raise ValueError('Full/pilot plan cardinality changed')
    table(out/'PLANNED_JOBS.csv',jobs);freeze(out/'JOB_PLAN.json',result);return result

def verify(prepared=DEFAULT,*,originals=True):
    import yaml
    prepared=Path(prepared);cfg=settings();verify_seal(prepared/'DATA_SEAL.json')
    if yaml.safe_load((PACKAGE/'configs/scoring_v1.yaml').read_text())!=cfg:raise ValueError('YAML/JSON config mismatch')
    verified=[]
    for name in ['TOKENIZATION_SEAL.json','SOURCE_REFERENCE_SEAL.json']:
        if (prepared/name).exists():verify_seal(prepared/name);verified.append(name)
    current=prepared/'CURRENT_PREFLIGHT.json'
    if current.exists():
        name=read(current)['seal']
        if Path(name).name!=name:raise ValueError('Preflight seal must be a local filename')
        verify_seal(prepared/name);verified.append(name)
    manifest=read(prepared/'SOURCE_MANIFEST.json');checked=0
    if originals:
        for path,h in manifest['files'].items():
            if sha(path)!=h:raise ValueError('Original study artifact changed: '+path)
            checked+=1
    roster=read(prepared/'OUTCOME_ROSTER.json')['rows'];counts=Counter(r['source_partition'] for r in roster)
    if dict(counts)!={'source':510,'factorial':400} or len({r['outcome_id'] for r in roster})!=910:raise ValueError('Roster integrity failure')
    import hashlib
    if any(hashlib.sha256(r['text'].encode()).hexdigest()!=r['text_sha256'] for r in roster):raise ValueError('Literal UTF-8 text hash changed')
    for mid,spec in cfg['models'].items():
        for name,entry in spec['metadata_files'].items():
            if sha(PACKAGE/'model_metadata'/mid/name)!=entry['sha256']:raise ValueError('Pinned metadata changed: '+name)
    return dict(status='PASS',original_inputs='VERIFIED' if originals else 'NOT_RECHECKED_ON_THIS_HOST',original_files_checked=checked,logical_outcomes=910,source=510,factorial=400,seals_verified=['DATA_SEAL.json']+verified,paid_calls=0,reward_scores='NOT_CHECKED_BY_PREFLIGHT_VERIFIER',new_preferences=0)

def bundle(prepared,destination):
    """Portable inputs/code, excluding envs, secrets and any model weights."""
    import tarfile,gzip,io
    prepared,destination=map(Path,[prepared,destination]);verify(prepared)
    files=[]
    for base in [PACKAGE,prepared]:
        for p in base.rglob('*'):
            if not p.is_file() or p==destination:continue
            rel=p.relative_to(base)
            if any(x in ['.pixi','__pycache__','.pytest_cache'] for x in rel.parts):continue
            if p.suffix in ['.safetensors','.bin','.pt','.pth'] or p.name.startswith('.env') and p.name!='.env.example':continue
            if not (p.name in ['pixi.lock','pixi.toml','.gitignore','.gitattributes','.env.example'] or p.suffix in ['.py','.md','.json','.jsonl','.csv','.npy','.yaml','.jinja','.txt','.log'] or p.name=='LICENSE'):continue
            files.append(p)
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w') as t:
        for p in sorted(set(files)):
            info=t.gettarinfo(str(p),arcname=str(p.relative_to(ROOT)));info.uid=info.gid=0;info.uname=info.gname='';info.mtime=0
            with p.open('rb') as f:t.addfile(info,f)
    b=gzip.compress(buf.getvalue(),mtime=0);destination.parent.mkdir(parents=True,exist_ok=True)
    if destination.exists() and destination.read_bytes()!=b:raise ValueError('Immutable bundle differs; version the destination')
    if not destination.exists():destination.write_bytes(b)
    result=dict(path=str(destination),sha256=sha(destination),bytes=destination.stat().st_size,files=len(set(files)),model_weights_included=False,contains_source_training_and_test_exports=True,remote_persisted=False)
    freeze(destination.with_suffix(destination.suffix+'.manifest.json'),result);return result
