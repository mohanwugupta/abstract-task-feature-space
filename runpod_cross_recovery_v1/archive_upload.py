"""Brief CPU-only upload/readback of final archive; no science or weights changed."""
import os,sys,json,time,uuid,hashlib,subprocess,base64
from pathlib import Path
from .control import API,write,budget,shutdown

def main(root,archive):
    root,archive=Path(root).resolve(),Path(archive).resolve();project=Path.cwd();api=API();now=time.time()
    cfg=dict(name='mohan-luna-cross-archive-'+uuid.uuid4().hex[:8],pod_id=None,total_cap=20,prior_reserve=3,compute_cap=.05,noncompute=16.95,hours=.25,max_rate=.2,start=now,deadline=now+900,approval='User approved completing recovery and permanent storage within cumulative20; CPU I/O only')
    budget(cfg);write(root/'ARCHIVE_CONTROL.json',cfg)
    with (root/'archive_watchdog.log').open('w') as log:
        p=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-m','runpod_cross_recovery_v1.control',str(root/'ARCHIVE_CONTROL.json')],cwd=project,stdout=log,stderr=log,stdin=subprocess.DEVNULL,start_new_session=True)
    write(root/'ARCHIVE_WATCHDOG_PROCESS.json',dict(pid=p.pid))
    for _ in range(25):
        if (root/'WATCHDOG.json').exists() and json.loads((root/'WATCHDOG.json').read_text())['status']=='ARMED':break
        time.sleep(1)
    else:raise ValueError('Archive watchdog not armed')
    pod={}
    try:
        catalog=api.call('GET','catalog/cpus?include=AVAILABILITY&product=POD&vcpuCount=2');write(root/'CPU_ARCHIVE_CATALOG_LAUNCH.json',catalog)
        choices=sorted([x for x in catalog['cpus'] if x.get('availability') in ['HIGH','MEDIUM','LOW'] and 0<x['price']['securePerVcpu']*2<=cfg['max_rate']],key=lambda x:x['price']['securePerVcpu'])
        if not choices:raise ValueError('No cheap available CPU')
        request=dict(name=cfg['name'],image=Path('/private/tmp/rm_image_digest.txt').read_text().strip(),cloud='SECURE',cpu=dict(id=choices[0]['id'],vcpuCount=2),disk=20,mounts={'global':[dict(volumeId='cmubcjykw000007jkeffgf2jh',path='/workspace')]},env={},cmd=['sleep','infinity'])
        write(root/'CPU_ARCHIVE_REQUEST.json',request)
        pod=api.call('POST','pods',request);cfg['pod_id']=pod['id'];write(root/'ARCHIVE_CONTROL.json',cfg)
        write(root/'CPU_ARCHIVE_CREATED.json',{k:pod.get(k) for k in ['id','name','status','cost','cpu','image','dataCenterId','mounts']})
        print('CPU_ARCHIVE_CREATED',pod['id'],pod['cost'],flush=True)
        if pod['cost']>cfg['max_rate']:raise ValueError('CPU price ceiling exceeded')
        for _ in range(100):
            if time.time()>cfg['deadline']-120:raise TimeoutError('CPU archive reserve reached')
            detail=api.call('GET','pods/'+pod['id'])
            if detail['status'] in ['ERROR','EXITED','TERMINATED']:raise ValueError('CPU Pod initialization failed')
            if detail['status']=='RUNNING':
                try:
                    r=api.execute(pod['id'],['python3','-c',"from pathlib import Path;print(Path('/workspace/results').is_dir())"])
                    if r['exitCode']==0 and 'True' in r['stdout']:break
                except RuntimeError:pass
            time.sleep(3)
        else:raise TimeoutError('CPU mount not ready')
        path='/tmp/luna_final_archive.tar.gz'
        with archive.open('rb') as f:
            offset=0
            while True:
                b=f.read(256*1024)
                if not b:break
                code="from pathlib import Path;import base64;p=Path("+repr(path)+");offset="+str(offset)+";assert (p.stat().st_size if p.exists() else 0)==offset;f=p.open('ab');f.write(base64.b64decode("+repr(base64.b64encode(b).decode())+"));f.close();print(p.stat().st_size)"
                r=api.execute(pod['id'],['python3','-c',code])
                offset+=len(b)
                if r['exitCode']!=0 or r.get('timedOut') or int(r['stdout'].strip())!=offset:raise ValueError('Uncertain upload offset; no automatic replay')
                if offset%(1024*1024)==0:print('ARCHIVE_UPLOAD_BYTES',offset,flush=True)
        digest=hashlib.sha256(archive.read_bytes()).hexdigest()
        target='/workspace/results/luna_pairwise_cross_encoder_v1/recovery_final_v1/'+archive.name
        code="""from pathlib import Path
import hashlib,shutil,json
source=Path(SOURCE);target=Path(TARGET);expected=EXPECTED
assert hashlib.sha256(source.read_bytes()).hexdigest()==expected
assert not target.exists(),'Preserve existing permanent archive'
target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
assert hashlib.sha256(target.read_bytes()).hexdigest()==expected
receipt=dict(status='PASS',path=str(target),sha256=expected,bytes=target.stat().st_size,global_readback_verified=True,cpu_only=True)
(target.parent/'GLOBAL_ARCHIVE_VERIFIED.json').write_text(json.dumps(receipt,indent=2)+'\\n')
print(json.dumps(receipt))
""".replace('SOURCE',repr(path)).replace('TARGET',repr(target)).replace('EXPECTED',repr(digest))
        r=api.execute(pod['id'],['python3','-c',code],timeout=25)
        if r['exitCode']!=0 or r.get('timedOut'):raise ValueError('Permanent archive not verified')
        receipt=json.loads(r['stdout']);write(root/'GLOBAL_ARCHIVE_VERIFIED.json',receipt);print('PERMANENT_ARCHIVE_VERIFIED',flush=True)
    finally:
        stopped=shutdown(api,cfg);end=time.time()
        write(root/'CPU_ARCHIVE_SHUTDOWN.json',dict(status='TERMINATED' if stopped else 'NOT_CONFIRMED',pod_id=cfg.get('pod_id'),time=end))
        write(root/'CPU_ARCHIVE_COST.json',dict(elapsed_seconds=end-now,rate=pod.get('cost'),compute_estimate=(end-now)/3600*pod.get('cost',0),disk_estimate=(end-now)/3600*20*.1/730,not_invoice=True,total_cap=20))
        cfg['deadline']=end;write(root/'ARCHIVE_CONTROL.json',cfg)
        print('CPU_ARCHIVE_TERMINATED',stopped,flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
