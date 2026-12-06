"""Versioned pilot retry after a documented setup-only failure. No full scoring."""
import json,time,uuid,subprocess,sys,base64,hashlib,concurrent.futures
from pathlib import Path
from datetime import datetime,timezone
from .control import API,write,validate_plan,shutdown

def main(root,worker_source='remote_pilot.py'):
    full_v2=worker_source=='full_fp32_v2_worker.py'
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    if (root/'CONTROL.json').exists():raise ValueError('Use a new immutable attempt directory')
    started=time.time();cfg=dict(name='mohan-pref-rm-pilot-'+uuid.uuid4().hex[:8],pod_id=None,envfile=str(Path('.env').resolve()),total_budget=19.0 if full_v2 else 19.6,prior_attempt_reserve_usd=1.0 if full_v2 else .4,compute_hours=2,max_gpu_rate=1.,non_compute_liability=12.,start_epoch=started,deadline_epoch=started+7200,storage_namespace='reward_model_outcome_scoring_v2' if full_v2 else 'reward_model_outcome_scoring_v1')
    validate_plan(cfg);write(root/'CONTROL.json',cfg);api=API(cfg['envfile'])
    with (root/'watchdog.log').open('wb') as log:
        process=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-m','reward_model_baselines.operations.control',str((root/'CONTROL.json').resolve())],stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    write(root/'WATCHDOG_PROCESS.json',dict(pid=process.pid,independent_session=True))
    for _ in range(35):
        if (root/'WATCHDOG.json').exists() and json.loads((root/'WATCHDOG.json').read_text())['status']=='ARMED':break
        time.sleep(1)
    else:raise ValueError('Watchdog did not arm; no resource created')
    try:
        request=dict(name=cfg['name'],image=Path('/private/tmp/rm_image_digest.txt').read_text().strip(),gpu=dict(id='NVIDIA RTX PRO 4000 Blackwell',count=1,minRamPerGpu=24,minVcpuCountPerGpu=8,minCudaVersion='12.8'),cloud='SECURE',dataCenterIds=['EU-RO-1'],disk=100,mounts={'global':[dict(volumeId='cmubcjykw000007jkeffgf2jh',path='/workspace')]},cmd=['sleep','infinity'],ports=[],env={})
        write(root/'CREATE_DISPATCHED.json',dict(time=time.time(),request=request))
        pod=api.call('POST','pods',request);cfg['pod_id']=pod['id'];write(root/'CONTROL.json',cfg);pid=pod['id']
        write(root/'POD_CREATED.json',{k:pod.get(k) for k in ['id','name','status','cost','gpu','image','cloud','dataCenterId','mounts','createdAt','startedAt']})
        if pod['cost']>cfg['max_gpu_rate']:raise ValueError('Actual GPU rate exceeds plan')
        print('POD_CREATED',pid,pod['cost'],flush=True)
        for _ in range(60):
            try:
                response=api.execute(pid,['python3','-c',"import os;assert os.path.isdir('/workspace/hot-cache/models');print('MOUNT_OK')"])
                if response['exitCode']==0:break
            except RuntimeError:pass
            time.sleep(5)
        else:raise ValueError('Pod did not become executable')
        installer="""import urllib.request,hashlib,tarfile,os
from pathlib import Path
p=Path('/root/scratch/pixi-install');p.mkdir(parents=True,exist_ok=True)
base='https://github.com/prefix-dev/pixi/releases/download/v0.85.0/';name='pixi-x86_64-unknown-linux-musl.tar.gz'
for item in [name,name+'.sha256']:
 with urllib.request.urlopen(base+item,timeout=60) as r:(p/item).write_bytes(r.read())
assert hashlib.sha256((p/name).read_bytes()).hexdigest()==(p/(name+'.sha256')).read_text().split()[0]
with tarfile.open(p/name) as t:t.extractall(p,filter='data')
os.chmod(p/'pixi',0o755);print('INSTALLER_VERIFIED')
"""
        r=api.execute(pid,['python3','-c',installer],timeout=25);write(root/'PIXI_INSTALL.json',r)
        if r['exitCode']!=0:raise ValueError('Pixi installer failed')
        bundle_path='artifacts/reward_model_outcome_scoring_v2/EXECUTION_BUNDLE_fp32_v2.tar.gz' if full_v2 else 'artifacts/reward_model_outcome_scoring_v1/PREFLIGHT_BUNDLE_v2.tar.gz'
        bundle=Path(bundle_path).read_bytes();chunks=[bundle[i:i+600000] for i in range(0,len(bundle),600000)]
        def upload(item):
            i,b=item;path=f'/root/scratch/rm-transfer/{i:04d}.part'
            code="import base64,hashlib;from pathlib import Path;p=Path("+repr(path)+");p.parent.mkdir(parents=True,exist_ok=True);b=base64.b64decode("+repr(base64.b64encode(b).decode())+");assert not p.exists() or hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(hashlib.sha256(b).hexdigest())+";p.write_bytes(b)"
            for attempt in range(4):
                try:
                    r=api.execute(pid,['python3','-c',code]);assert r['exitCode']==0;return
                except Exception:
                    if attempt==3:raise
                    time.sleep(2**attempt)
        with concurrent.futures.ThreadPoolExecutor(4) as pool:list(pool.map(upload,enumerate(chunks)))
        code="from pathlib import Path;import hashlib,tarfile;p=Path('/root/scratch/rm-transfer');b=b''.join(x.read_bytes() for x in sorted(p.glob('*.part')));assert hashlib.sha256(b).hexdigest()=="+repr(hashlib.sha256(bundle).hexdigest())+";a=Path('/root/scratch/rm_bundle.tar.gz');a.write_bytes(b);dest=Path('/root/projects/abstract-task-feature-space');dest.mkdir(parents=True,exist_ok=True);t=tarfile.open(a);t.extractall(dest,filter='data');t.close();print('SEALED_BUNDLE_VERIFIED')"
        r=api.execute(pid,['python3','-c',code]);write(root/'TRANSFER_VERIFICATION.json',r)
        if r['exitCode']!=0:raise ValueError('Bundle verification failed')
        auth=json.loads(Path('reward_model_baselines/configs/authorization.example.json').read_text())
        auth.update(authorized=True,approval_record='Original $20 total; user requested debugging; earlier two attempts preserved with $0.40 reserve',scope=['pilot'],compute_budget_usd=2,total_budget_usd=19.6,non_compute_max_liability_usd=12,gpu_rate_usd_hour=pod['cost'],max_runtime_seconds=7200,checkpoint_download_authorized=True,maintainer_approved=True,license_approved=True,billing_timeout_verified=True,pod_id=pid,pod_started_at_utc=datetime.fromtimestamp(started,timezone.utc).isoformat(),billing_deadline_utc=datetime.fromtimestamp(cfg['deadline_epoch'],timezone.utc).isoformat(),approved_local_staging=True,approved_model_paths={mid:'/root/scratch/models/'+Path(p).name for mid,p in auth['approved_model_paths'].items()},operations_scope='numerical_diagnostics' if worker_source!='remote_pilot.py' else 'pilot')
        if full_v2:auth.update(scope=['pilot','full'],total_budget_usd=19.0,approval_record='User: continue pilot with corrected precision and, only if both pilots work, finish full experiment; original $20 total, $1 reserved for prior attempts',operations_scope='fp32_v2_pilot_then_full',prior_attempt_reserve_usd=1.0)
        write(root/'AUTHORIZATION.json',auth)
        for source,destination in [(worker_source,'/root/scratch/remote_pilot.py'),('bootstrap_fp32_v2.py' if full_v2 else 'bootstrap.py','/root/scratch/rm_pilot/bootstrap.py')]:
            b=(Path(__file__).parent/source).read_bytes();compile(b,source,'exec')
            code="from pathlib import Path;import base64;p=Path("+repr(destination)+");p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(base64.b64decode("+repr(base64.b64encode(b).decode())+"))"
            r=api.execute(pid,['python3','-c',code]);assert r['exitCode']==0
        code="from pathlib import Path;import subprocess;p=Path('/root/scratch/rm_pilot');(p/'AUTHORIZATION.json').write_text("+repr(json.dumps(auth))+"+'\\n');f=(p/'BOOTSTRAP.log').open('wb');proc=subprocess.Popen(['python3',str(p/'bootstrap.py')],stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True);print(proc.pid)"
        r=api.execute(pid,['python3','-c',code]);write(root/'BOOTSTRAP_DISPATCH.json',r);assert r['exitCode']==0
        print('PILOT_BOOTSTRAP_RUNNING',flush=True)
    except BaseException as exc:
        write(root/'LAUNCH_FAILURE.json',dict(error_type=type(exc).__name__))
        stopped=shutdown(api,cfg);write(root/'SHUTDOWN_VERIFIED.json',dict(status='TERMINATED' if stopped else 'NOT_CONFIRMED',time=time.time()))
        cfg['deadline_epoch']=time.time();write(root/'CONTROL.json',cfg)
        raise
    from .monitor import main as monitor
    monitor(root)

if __name__=='__main__':main(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else 'remote_pilot.py')
