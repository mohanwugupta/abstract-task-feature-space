"""Wait for this pilot, verify persistent/local archives, then delete only its Pod."""
import json,time,base64,hashlib,tarfile
from pathlib import Path
from .control import API,write,shutdown

def main(root):
    root=Path(root);cfg=json.loads((root/'CONTROL.json').read_text());api=API(cfg['envfile']);pid=cfg['pod_id']
    while time.time()<cfg['deadline_epoch']-60:
        try:
            r=api.execute(pid,['python3','-c',"from pathlib import Path;p=Path('/root/scratch/rm_pilot/BOOTSTRAP_STATUS.json');print(p.read_text() if p.exists() else '{}')"])
            if r['exitCode']!=0:raise ValueError('Remote status check failed')
            status=json.loads(r['stdout']);stage=status.get('stage','STARTING')
            with (root/'MONITOR.jsonl').open('a') as f:f.write(json.dumps(dict(time=time.time(),stage=stage))+'\n')
            print(stage,flush=True)
            if stage in ['PILOT_COMPLETE','FAILED']:break
        except Exception as exc:
            print('Status check retry: '+type(exc).__name__,flush=True)
        time.sleep(20)
    else:raise TimeoutError('Deadline reserve reached; independent controller terminates Pod')
    # Final capture also covers setup failures and all attempt logs.
    code="""import tarfile,hashlib,shutil,json,os
from pathlib import Path
local=Path('/root/scratch/rm_pilot');archive=Path('/root/scratch/pilot_controller_final.tar.gz')
with tarfile.open(archive,'w:gz') as t:t.add(local,arcname='pilot_live_v1')
target=Path(__PERMANENT_ARCHIVE_TARGET__)
target.parent.mkdir(parents=True,exist_ok=True)
assert not target.exists(),'Preserve existing archive'
shutil.copyfile(archive,target);os.sync()
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4194304),b''):h.update(b)
 return h.hexdigest()
assert sha(archive)==sha(target)
result=dict(path=str(target),sha256=sha(target),bytes=target.stat().st_size,readback_verified=True)
(target.parent/'CONTROLLER_VERIFIED.json').write_text(json.dumps(result)+'\\n')
print(json.dumps(result))
""".replace('__PERMANENT_ARCHIVE_TARGET__',repr('/workspace/results/'+cfg.get('storage_namespace','reward_model_outcome_scoring_v1')+('/full_fp32_v2_' if cfg.get('storage_namespace')=='reward_model_outcome_scoring_v2' else '/pilot_live_v1_')+pid+'/pilot_controller_final.tar.gz'))
    r=api.execute(pid,['python3','-c',code],timeout=25)
    if r.get('timedOut') or r['exitCode']!=0:raise RuntimeError('Final persistent archive failed: '+r.get('stderr','')[-1500:])
    receipt=json.loads(r['stdout']);write(root/'PERSISTENT_STORAGE_VERIFIED.json',receipt)
    data=bytearray()
    for offset in range(0,receipt['bytes'],150000):
        code="import base64;f=open("+repr(receipt['path'])+",'rb');f.seek("+str(offset)+");print(base64.b64encode(f.read(150000)).decode())"
        result=api.execute(pid,['python3','-c',code]);assert result['exitCode']==0 and not result['truncated']
        data.extend(base64.b64decode(result['stdout']))
    if hashlib.sha256(data).hexdigest()!=receipt['sha256']:raise ValueError('Local reload differs from persistent archive')
    local=root/'pilot_controller_final.tar.gz';local.write_bytes(data)
    with tarfile.open(local) as t:t.extractall(root/'reloaded',filter='data')
    write(root/'LOCAL_RELOAD_VERIFIED.json',dict(status='PASS',sha256=receipt['sha256'],bytes=len(data),persisted_path=receipt['path']))
    if not shutdown(api,cfg):raise RuntimeError('Pod termination not confirmed')
    write(root/'SHUTDOWN_VERIFIED.json',dict(status='TERMINATED',pod_id=pid,time=time.time(),persistent_copy_verified=True,local_reload_verified=True,final_worker_stage=stage))
    # Let the independent watchdog verify the empty owned set and exit as well.
    cfg['deadline_epoch']=time.time();write(root/'CONTROL.json',cfg)
    print('PERSISTENT_STORAGE_AND_LOCAL_COPY_VERIFIED_POD_TERMINATED',flush=True)

if __name__=='__main__':
    import sys
    main(sys.argv[1])
