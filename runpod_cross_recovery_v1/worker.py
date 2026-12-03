"""Run only frozen scientific stages; concurrent verified immutable backups."""
import os,json,subprocess,shutil,time,sys,threading,signal
from pathlib import Path
from backup import sync_sealed,sha
PROJECT=Path('/root/projects/abstract-task-feature-space');WORK=Path('/root/scratch/cross_recovery');RUN=WORK/'run'
DEST=Path('/workspace/results/luna_pairwise_cross_encoder_v1')/('recovery_'+os.environ['RUNPOD_POD_ID'])
index={};lock=threading.Lock();stop=threading.Event();errors=[]
def save(name,d):
    p=WORK/name;q=p.with_suffix('.part');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def backup(final=False):
    global index
    with lock:
        index=sync_sealed(RUN,DEST/'run',index,final=final)
        for name,entry in index.items():entry.setdefault('global_path',str(DEST/'run'/name))
        save('BACKUP_INDEX.json',dict(files=index,global_root=str(DEST/'run'),time=time.time(),readback_verified=True))
def monitor():
    while not stop.wait(30):
        try:backup()
        except BaseException as e:errors.append(type(e).__name__+': '+str(e));return

def main():
    os.environ.update(HF_HOME='/root/scratch/hf',HF_HUB_ENABLE_HF_TRANSFER='0',HF_HUB_DISABLE_XET='1',TOKENIZERS_PARALLELISM='false',CUBLAS_WORKSPACE_CONFIG=':4096:8',SPAR_SCRATCH='/root/scratch',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='0')
    os.environ['PYTHONPATH']=str(PROJECT)
    pkg=PROJECT/'luna_pairwise_cross_encoder';pixi='/root/scratch/pixi-install/pixi'
    save('STATUS.json',dict(status='INSTALLING_LOCKED_ENVIRONMENT',time=time.time()))
    with (WORK/'ENVIRONMENT.log').open('w') as f:subprocess.run([pixi,'install','--locked','--manifest-path',str(pkg/'pixi.toml')],cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,check=True)
    python=str(pkg/'.pixi/envs/default/bin/python')
    lockmodel=json.loads((pkg/'model_metadata/MODEL.lock.json').read_text());shared=Path(lockmodel['shared_path']);local=Path('/root/scratch/modernbert_snapshot');local.mkdir()
    expected={n:v['sha256'] for n,v in lockmodel['metadata'].items()};expected.update({r['rfilename']:r['lfs']['sha256'] for r in lockmodel['weights']})
    for name,h in expected.items():
        shutil.copyfile(shared/name,local/name)
        if sha(local/name)!=h:raise ValueError('Existing pinned model-cache mismatch; no new downloads')
    save('MODEL_REUSE_VERIFIED.json',dict(revision=lockmodel['revision'],files=expected,shared_path=str(shared)))
    global index
    origin=json.loads((WORK/'ORIGIN_BACKUP.json').read_text())
    index=dict(origin['files'])
    RUN.mkdir()
    for name,entry in index.items():
        target=RUN/name;target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(entry['global_path'],target)
        if sha(target)!=entry['sha256']:raise ValueError('Original checkpoint/receipt restore mismatch: '+name)
    save('ORIGINAL_RESTORE_VERIFIED.json',dict(files=len(index),bytes=sum(e['bytes'] for e in index.values()),origin=origin['global_root'],all_weights_verified=True))
    backup(final=True);thread=threading.Thread(target=monitor,daemon=True);thread.start()
    auth=json.loads((WORK/'AUTHORIZATION.json').read_text());from datetime import datetime
    deadline=datetime.fromisoformat(auth['deadline_utc']).timestamp()
    for stage in ['freeze','evaluate','report','verify']:
        if time.time()>=deadline:raise TimeoutError('Training and analysis cutoff reached')
        save('STATUS.json',dict(status='RUNNING_'+stage,time=time.time()))
        command=[python,'-m','luna_pairwise_cross_encoder',stage,'--run',str(RUN)]
        if stage=='freeze':command=[python,str(WORK/'validation_patch.py'),str(RUN),str(local),str(WORK/'AUTHORIZATION.json')]
        with (WORK/(stage+'.log')).open('w') as f:
            child=subprocess.Popen(command,cwd=PROJECT,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            while child.poll() is None:
                if errors or time.time()>=deadline:
                    os.killpg(child.pid,signal.SIGTERM)
                    try:child.wait(timeout=30)
                    except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
                    raise RuntimeError('Backup failure: '+str(errors) if errors else 'Absolute training/analysis cutoff reached')
                time.sleep(5)
            if child.returncode:raise RuntimeError('Frozen stage failed: '+stage)
        backup(final=True)
    save('STATUS.json',dict(status='COMPLETE',time=time.time(),no_new_preferences=True))

if __name__=='__main__':
    try:main()
    except BaseException as e:save('STATUS.json',dict(status='FAILED_STOP',error=type(e).__name__+': '+str(e),time=time.time()))
    finally:
        stop.set()
        try:
            backup(final=True)
            # Logs/receipts are separate immutable terminal snapshot, not scientific data.
            dest=DEST/'operations_terminal';dest.mkdir(parents=True,exist_ok=True)
            for p in WORK.iterdir():
                if p.is_file() and p.suffix in ['.json','.log','.py']:shutil.copyfile(p,dest/p.name)
            save('FINISHED.json',dict(time=time.time(),backup_ok=True))
        except BaseException as e:save('FINISHED.json',dict(time=time.time(),backup_ok=False,error=type(e).__name__))
