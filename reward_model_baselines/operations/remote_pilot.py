"""Authorized two-model pilot. Run only on our Pod, with local scratch ledgers."""
import json,os,sys,subprocess,time,hashlib,shutil,tarfile,urllib.request
from pathlib import Path
PROJECT=Path('/root/projects/abstract-task-feature-space')
RESULT=Path('/workspace/results/reward_model_outcome_scoring_v1')/('pilot_live_v1_'+os.environ['RUNPOD_POD_ID'])
LOCAL=Path('/root/scratch/rm_pilot');LOCAL.mkdir(parents=True,exist_ok=True)

def save(name,value):
    (LOCAL/name).write_text(json.dumps(value,indent=2)+'\n')

def checksum(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()

def sync(stage):
    RESULT.mkdir(parents=True,exist_ok=True)
    archive=Path('/root/scratch')/('pilot_'+stage+'.tar.gz')
    with tarfile.open(archive,'w:gz') as t:t.add(LOCAL,arcname='pilot_live_v1')
    target=RESULT/archive.name
    if target.exists():raise ValueError('Refusing overwrite of persistent pilot archive')
    shutil.copyfile(archive,target)
    if checksum(archive)!=checksum(target):raise ValueError('Persistent archive readback mismatch')
    payload=dict(stage=stage,archive=str(target),sha256=checksum(target),bytes=target.stat().st_size,readback_verified=True)
    (RESULT/('VERIFIED_'+stage+'.json')).write_text(json.dumps(payload,indent=2)+'\n')
    save('PERSISTENCE_'+stage+'.json',payload)

def main():
    os.environ.update(SPAR_SCRATCH='/root/scratch',HF_HOME='/root/scratch/hf',CUDA_VISIBLE_DEVICES='0',HF_HUB_DISABLE_XET='1',HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8')
    os.chdir(PROJECT)
    from reward_model_baselines.core import settings
    cfg=settings();auth=json.loads((LOCAL/'AUTHORIZATION.json').read_text());python=PROJECT/'reward_model_baselines/.pixi/envs/default/bin/python'
    if not Path('/workspace/hot-cache/models').is_dir():raise ValueError('Approved shared model-pool mount missing')
    # A Global Volume is object-backed: environments, locks and live ledgers
    # stay local. Only verified immutable snapshots/archives are copied there.
    sync('setup')
    for mid,spec in cfg['models'].items():
        if time.time()>__import__('datetime').datetime.fromisoformat(auth['billing_deadline_utc']).timestamp()-300:raise TimeoutError('Insufficient deadline reserve')
        dest=Path(auth['approved_model_paths'][mid]);dest.mkdir(parents=True,exist_ok=True)
        names=list(spec['metadata_files'])+[w['rfilename'] for w in spec['weight_files']]+['model.safetensors.index.json']
        # Download is explicitly authorized, pinned, and separate from offline scoring.
        script="""import sys,json,os
from huggingface_hub import snapshot_download
os.environ['HF_HUB_OFFLINE']='0';os.environ['TRANSFORMERS_OFFLINE']='0'
snapshot_download(sys.argv[1],revision=sys.argv[2],local_dir=sys.argv[3],allow_patterns=json.loads(sys.argv[4]),token=False,max_workers=4)
"""
        with (LOCAL/(mid+'_download.log')).open('w') as f:subprocess.run([str(python),'-c',script,spec['repo_id'],spec['revision'],str(dest),json.dumps(names)],env=dict(os.environ,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0'),stdout=f,stderr=subprocess.STDOUT,check=True)
        from reward_model_baselines.score_outcomes import verify_snapshot
        verify_snapshot(spec,dest)
        shared=Path(spec['shared_path']);shared.mkdir(parents=True,exist_ok=True);verified=[]
        for name in names:
            source=dest/name
            if not source.exists():raise ValueError('Missing pinned checkpoint file '+name)
            target=shared/name;expected=checksum(source)
            if target.exists():
                if checksum(target)!=expected:raise ValueError('Shared file differs; refuse overwrite')
            else:shutil.copyfile(source,target)
            if checksum(target)!=expected:raise ValueError('Shared checkpoint readback mismatch')
            verified.append(dict(file=name,sha256=expected,bytes=source.stat().st_size))
        save(mid+'_STORAGE.json',dict(model_id=mid,revision=spec['revision'],shared_path=str(shared),local_staging=str(dest),reason='Global Volume lacks POSIX locking; downloads/cache and scoring run locally',files=verified))
        with (LOCAL/(mid+'_pilot.log')).open('w') as f:
            subprocess.run([str(python),'-m','reward_model_baselines','score','--scope','pilot','--run',str(LOCAL/'scores'),'--model',mid,'--checkpoint',str(dest),'--authorization',str(LOCAL/'AUTHORIZATION.json')],stdout=f,stderr=subprocess.STDOUT,check=True)
        sync(mid)
    save('FINAL_STATUS.json',dict(status='PILOT_COMPLETE',models=list(cfg['models']),logical_scores=80,scope='PILOT_ONLY_NO_FULL_SCORING_OR_PREFERENCE_FITTING'))
    sync('complete')

if __name__=='__main__':
    try:main()
    except BaseException as exc:
        save('FAILURE.json',dict(status='FAILED',exception_type=type(exc).__name__))
        try:sync('failure')
        except Exception:pass
        raise
