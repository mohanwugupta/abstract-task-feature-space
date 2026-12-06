"""Pinned model installation + authorized smoke, with immutable Global backup."""
import os,json,subprocess,hashlib,shutil,tarfile,time,sys
from pathlib import Path
PROJECT=Path('/root/projects/abstract-task-feature-space');WORK=Path('/root/scratch/cross_smoke');RUN=WORK/'run';WORK.mkdir(parents=True,exist_ok=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()
def save(name,d):(WORK/name).write_text(json.dumps(d,indent=2)+'\n')
def main():
    os.environ.update(HF_HOME='/root/scratch/hf',HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',SPAR_SCRATCH='/root/scratch',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0')
    pkg=PROJECT/'luna_pairwise_cross_encoder';pixi='/root/scratch/pixi-install/pixi'
    with (WORK/'ENVIRONMENT.log').open('w') as f:subprocess.run([pixi,'install','--locked','--manifest-path',str(pkg/'pixi.toml')],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    python=str(pkg/'.pixi/envs/default/bin/python')
    with (WORK/'VERIFY.log').open('w') as f:subprocess.run([python,'-m','luna_pairwise_cross_encoder','verify'],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    # Read actual pinned lab registry and run its real model-list/check helper.
    infra=Path('/root/projects/SPAR-Super-Lab-Infra')
    subprocess.run(['git','clone','--quiet','https://github.com/mohanwugupta/SPAR-Super-Lab-Infra.git',str(infra)],check=True)
    subprocess.run(['git','checkout','--quiet','4cde20faec336b8613aa6de2177a6272f7619f25'],cwd=infra,check=True)
    with (WORK/'MODEL_POOL_BEFORE.log').open('w') as f:subprocess.run([python,'scripts/model_pool.py','list'],cwd=infra,stdout=f,stderr=subprocess.STDOUT,check=True)
    lock=json.loads((pkg/'model_metadata/MODEL.lock.json').read_text());local=Path('/root/scratch/modernbert_snapshot');shared=Path(lock['shared_path']);names=list(lock['metadata'])+[r['rfilename'] for r in lock['weights']]
    if all((shared/n).is_file() for n in names):
        local.mkdir(exist_ok=True)
        for n in names:shutil.copyfile(shared/n,local/n)
        origin='existing shared snapshot'
    else:
        script="from huggingface_hub import snapshot_download;import sys,json;snapshot_download('answerdotai/ModernBERT-base',revision=sys.argv[1],local_dir=sys.argv[2],allow_patterns=json.loads(sys.argv[3]),token=False,max_workers=4)"
        with (WORK/'DOWNLOAD.log').open('w') as f:subprocess.run([python,'-c',script,lock['revision'],str(local),json.dumps(names)],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,HF_HUB_OFFLINE='0',TRANSFORMERS_OFFLINE='0'),check=True)
        origin='user-approved public pinned download'
    expected={n:v['sha256'] for n,v in lock['metadata'].items()};expected.update({r['rfilename']:r['lfs']['sha256'] for r in lock['weights']})
    shared.mkdir(parents=True,exist_ok=True);receipt=[]
    for n in names:
        if sha(local/n)!=expected[n]:raise ValueError('Local pinned checksum failure')
        target=shared/n
        if target.exists():
            if sha(target)!=expected[n]:raise ValueError('Preserve existing mismatched shared file')
        else:shutil.copyfile(local/n,target)
        if sha(target)!=expected[n]:raise ValueError('Global readback checksum failure')
        receipt.append(dict(file=n,sha256=expected[n],bytes=(local/n).stat().st_size))
    save('MODEL_STORAGE_VERIFIED.json',dict(status='PASS',origin=origin,shared_path=str(shared),revision=lock['revision'],files=receipt,maintainer_authorization='User approved requested ModernBERT addition with $5 smoke budget'))
    marker=shared/'.spar_model.json'
    if not marker.exists():marker.write_text(json.dumps(dict(slug='modernbert_base',repo_id=lock['repo_id'],requested_revision=lock['revision'],resolved_revision=lock['revision'],downloaded_at_unix=time.time()))+'\n')
    # Approved registry addition in this disposable checkout; upstream original
    # snapshot is preserved and a separate registry PR can be reviewed later.
    import_text="import yaml,sys;from pathlib import Path;p=Path(sys.argv[1]);d=yaml.safe_load(p.read_text());a=yaml.safe_load(Path(sys.argv[2]).read_text());d['models'].update(a['models']);p.write_text(yaml.safe_dump(d,sort_keys=False))"
    subprocess.run([python,'-c',import_text,str(infra/'configs/model_registry.yaml'),str(pkg/'configs/MODEL_REGISTRY_PROPOSAL.yaml')],check=True)
    shutil.copyfile(infra/'configs/model_registry.yaml',WORK/'INSTALLED_REGISTRY_PROPOSAL.yaml')
    with (WORK/'MODEL_POOL_AFTER.log').open('w') as f:
        subprocess.run([python,'scripts/model_pool.py','list'],cwd=infra,stdout=f,stderr=subprocess.STDOUT,check=True)
        subprocess.run([python,'scripts/model_pool.py','check','modernbert_base'],cwd=infra,stdout=f,stderr=subprocess.STDOUT,check=True)
    with (WORK/'SMOKE.log').open('w') as f:subprocess.run([python,'-m','luna_pairwise_cross_encoder','smoke','--run',str(RUN),'--snapshot',str(local),'--authorization',str(WORK/'AUTHORIZATION.json'),'--microbatch','4'],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    save('STATUS.json',dict(status='SMOKE_COMPLETE',pod_id=os.environ['RUNPOD_POD_ID'],time=time.time(),no_full_training=True))

def archive():
    dest=Path('/workspace/results/luna_pairwise_cross_encoder_v1')/('smoke_'+os.environ['RUNPOD_POD_ID']);dest.mkdir(parents=True,exist_ok=True)
    archive=Path('/root/scratch/cross_smoke_science.tar.gz')
    with tarfile.open(archive,'w:gz',compresslevel=1) as t:
        for p in WORK.rglob('*'):
            if p.is_file() and not p.name.startswith('scratch_resume'):t.add(p,arcname='cross_smoke/'+str(p.relative_to(WORK)),recursive=False)
    target=dest/archive.name
    if target.exists():raise ValueError('Preserve previous archive')
    shutil.copyfile(archive,target)
    if sha(target)!=sha(archive):raise ValueError('Persistent archive readback differs')
    save('GLOBAL_ARCHIVE_VERIFIED.json',dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,readback_verified=True))
    # Small summary/receipts independent of large learned checkpoints.
    for name in ['STATUS.json','GLOBAL_ARCHIVE_VERIFIED.json','MODEL_STORAGE_VERIFIED.json']:
        if (WORK/name).exists():shutil.copyfile(WORK/name,dest/name)

if __name__=='__main__':
    try:main()
    except BaseException as e:
        save('STATUS.json',dict(status='FAILED_STOP',exception_type=type(e).__name__,time=time.time()))
        raise
    finally:
        try:archive()
        finally:save('FINISHED.json',dict(time=time.time()))
