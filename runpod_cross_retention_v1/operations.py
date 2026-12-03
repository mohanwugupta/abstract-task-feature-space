"""CPU-only authorized retention; retained weights and scientific results unchanged."""
import os,sys,json,time,uuid,hashlib,subprocess,base64
from pathlib import Path
from runpod_cross_recovery_v1.control import API,write,budget,shutdown

def main(root):
    root=Path(root).resolve();project=Path.cwd();api=API();now=time.time()
    cfg=dict(name='mohan-luna-cross-retention-'+uuid.uuid4().hex[:8],pod_id=None,total_cap=20,prior_reserve=3,compute_cap=.1,noncompute=16.9,hours=.5,max_rate=.2,start=now,deadline=now+1800,approval='User explicitly approved retaining16 selected/final checkpoints, deleting52 unneeded checkpoints with manifest updates; existing total20 cap; CPU I/O only')
    budget(cfg);write(root/'RETENTION_CONTROL.json',cfg)
    with (root/'retention_watchdog.log').open('w') as log:
        p=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-m','runpod_cross_recovery_v1.control',str(root/'RETENTION_CONTROL.json')],cwd=project,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    write(root/'RETENTION_WATCHDOG_PROCESS.json',dict(pid=p.pid))
    for _ in range(25):
        if (root/'WATCHDOG.json').exists() and json.loads((root/'WATCHDOG.json').read_text())['status']=='ARMED':break
        time.sleep(1)
    else:raise ValueError('Archive watchdog not armed')
    pod={}
    try:
        catalog=api.call('GET','catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2');write(root/'CPU_RETENTION_CATALOG_LAUNCH.json',catalog)
        choices=sorted([x for x in catalog['cpus'] if x.get('availability') in ['HIGH','MEDIUM','LOW'] and 0<x['price']['securePerVcpu']*2<=cfg['max_rate']],key=lambda x:x['price']['securePerVcpu'])
        if not choices:raise ValueError('No cheap available CPU')
        request=dict(name=cfg['name'],image=Path('/private/tmp/rm_image_digest.txt').read_text().strip(),cloud='SECURE',cpu=dict(id=choices[0]['id'],vcpuCount=2),disk=20,mounts={'global':[dict(volumeId='cmubcjykw000007jkeffgf2jh',path='/workspace')]},env={},cmd=['sleep','infinity'])
        write(root/'CPU_RETENTION_REQUEST.json',request)
        pod=api.call('POST','pods',request);cfg['pod_id']=pod['id'];write(root/'RETENTION_CONTROL.json',cfg)
        write(root/'CPU_RETENTION_CREATED.json',{k:pod.get(k) for k in ['id','name','status','cost','cpu','image','dataCenterId','mounts']})
        print('CPU_RETENTION_CREATED',pod['id'],pod['cost'],flush=True)
        if pod['cost']>cfg['max_rate']:raise ValueError('CPU price ceiling exceeded')
        for _ in range(100):
            if time.time()>cfg['deadline']-120:raise TimeoutError('CPU retention reserve reached')
            detail=api.call('GET','pods/'+pod['id'])
            if detail['status'] in ['ERROR','EXITED','TERMINATED']:raise ValueError('CPU Pod initialization failed')
            if detail['status']=='RUNNING':
                try:
                    r=api.execute(pod['id'],['python3','-c',"from pathlib import Path;print(Path('/workspace/results').is_dir())"])
                    if r['exitCode']==0 and 'True' in r['stdout']:break
                except RuntimeError:pass
            time.sleep(3)
        else:raise TimeoutError('CPU mount not ready')
        api.execute(pod['id'],['python3','-c',"from pathlib import Path;Path('/tmp/luna_retention').mkdir()"])
        items=[(root/'PLAN.json','PLAN.json'),(project/'runpod_cross_retention_v1/retention.py','retention.py'),(project/'runpod_cross_retention_v1/remote_worker.py','remote_worker.py'),(root/'smoke_live_v1_metadata_only_v1.tar.gz','SMOKE_METADATA_ONLY_v1.tar.gz')]
        for source,name in items:
            data=source.read_bytes();code="from pathlib import Path;import base64;p=Path('/tmp/luna_retention')/"+repr(name)+";assert not p.exists();p.write_bytes(base64.b64decode("+repr(base64.b64encode(data).decode())+"));print(p.stat().st_size)"
            r=api.execute(pod['id'],['python3','-c',code])
            if r['exitCode']!=0 or r.get('timedOut') or int(r['stdout'].strip())!=len(data):raise ValueError('Uncertain retention upload')
        code="from pathlib import Path;import subprocess;p=Path('/tmp/luna_retention');f=(p/'worker.log').open('w');c=subprocess.Popen(['python3',str(p/'remote_worker.py')],cwd=p,stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True);print(c.pid)"
        r=api.execute(pod['id'],['python3','-c',code]);write(root/'WORKER_DISPATCH.json',r)
        if r['exitCode']!=0 or r.get('timedOut'):raise ValueError('Uncertain worker dispatch; no automatic retry')
        while time.time()<cfg['deadline']-90:
            r=api.execute(pod['id'],['python3','-c',"from pathlib import Path;import json;p=Path('/tmp/luna_retention/STATUS.json');print(p.read_text() if p.exists() else json.dumps({'status':'STARTING'}))"])
            state=json.loads(r['stdout']);write(root/'GLOBAL_PROGRESS.json',state);print(state,flush=True)
            if state['status'] in ['COMPLETE','FAILED']:break
            time.sleep(15)
        else:raise TimeoutError('Pruning deadline reached; inspect permanent receipts before retry')
        if state['status']!='COMPLETE':raise ValueError('Remote pruning failed: '+str(state))
        write(root/'GLOBAL_PRUNING_RECEIPT.json',state)
    finally:
        stopped=shutdown(api,cfg);end=time.time()
        write(root/'CPU_RETENTION_SHUTDOWN.json',dict(status='TERMINATED' if stopped else 'NOT_CONFIRMED',pod_id=cfg.get('pod_id'),time=end))
        write(root/'CPU_RETENTION_COST.json',dict(elapsed_seconds=end-now,rate=pod.get('cost'),compute_estimate=(end-now)/3600*pod.get('cost',0),disk_estimate=(end-now)/3600*20*.1/730,not_invoice=True,total_cap=20))
        cfg['deadline']=end;write(root/'RETENTION_CONTROL.json',cfg)
        print('CPU_RETENTION_TERMINATED',stopped,flush=True)
if __name__=='__main__':main(sys.argv[1])
