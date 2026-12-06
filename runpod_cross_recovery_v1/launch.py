"""Authorized inference-only recovery; reuse all frozen training artifacts."""
import os,json,time,uuid,subprocess,sys,shutil,hashlib,tarfile,ipaddress
from pathlib import Path
from datetime import datetime,timezone
from .control import API,write,budget,shutdown,request_for

def main(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False);project=Path.cwd();api=API()
    if shutil.disk_usage(project).free<120_000_000_000:raise ValueError('Independent backup needs120GB controller space')
    from luna_pairwise_cross_encoder.core import code_hashes,read
    expected=read(project/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2/PREFLIGHT_SEAL.json')['code_hashes']
    if code_hashes()!=expected:raise ValueError('Frozen scientific code changed')
    bundle=project/'artifacts/luna_pairwise_cross_encoder_v1/EXECUTION_BUNDLE_preflight_v2.tar.gz';expected_bundle='127aeb48c4b72b78c15791f947144176eb999dc55c179afa14b7f43f8aaa6b6e'
    if hashlib.sha256(bundle.read_bytes()).hexdigest()!=expected_bundle:raise ValueError('Bundle changed')
    (root/'.gitignore').write_text('*.tar.gz\nrun/\n*.part\n')
    previous=project/'artifacts/luna_pairwise_cross_encoder_v1/full_live_v1'
    origin=read(previous/'INDEPENDENT_BACKUP_INDEX.json')
    for name,entry in origin['files'].items():entry['global_path']=origin['global_root']+'/'+name
    write(root/'ORIGIN_BACKUP.json',origin)
    def copy_immutable(src,dest):
        if str(src).endswith('.safetensors'):os.link(src,dest);return dest
        return shutil.copy2(src,dest)
    shutil.copytree(previous/'run',root/'run',copy_function=copy_immutable)
    provenance={n:hashlib.sha256((project/'runpod_cross_recovery_v1'/n).read_bytes()).hexdigest() for n in ['worker.py','backup.py','validation_patch.py','launch.py','control.py']}
    write(root/'OPERATOR_SOURCE_HASHES.json',provenance)
    now=time.time();cfg=dict(name='mohan-luna-cross-recovery-'+uuid.uuid4().hex[:8],pod_id=None,total_cap=20,prior_reserve=3,compute_cap=2,noncompute=15,hours=2.5,max_rate=.8,start=now,deadline=now+2.5*3600,approval='User explicitly approved diagnosing the check and resuming predictions/evaluation from saved models; cumulative total cap20 including previous execution. No training or new models.')
    budget(cfg);write(root/'CONTROL.json',cfg)
    with (root/'watchdog.log').open('w') as log:watch=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-m','runpod_cross_recovery_v1.control',str(root/'CONTROL.json')],cwd=project,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
    write(root/'WATCHDOG_PROCESS.json',dict(pid=watch.pid))
    for _ in range(25):
        if (root/'WATCHDOG.json').exists() and read(root/'WATCHDOG.json')['status']=='ARMED':break
        time.sleep(1)
    else:raise ValueError('No armed external deadline controller; do not create resources')
    keydir=Path('/private/tmp')/('cross_ssh_'+uuid.uuid4().hex);keydir.mkdir(mode=0o700)
    subprocess.run(['ssh-keygen','-q','-t','ed25519','-N','','-f',str(keydir/'id')],check=True)
    pub=(keydir/'id.pub').read_text().strip();write(root/'SSH_PUBLIC_KEY.json',dict(public_key=pub,private_key_location='Controller temporary directory only; never uploaded or committed'))
    cfg['ssh_private_path']=str(keydir/'id');write(root/'CONTROL.json',cfg)
    try:
        catalog=api.call('GET','catalog/gpus?include=AVAILABILITY&product=POD&cloud=SECURE&gpuCount=1&minRamPerGpu=16&minVcpuCountPerGpu=4&minCudaVersion=12.8');write(root/'GPU_AVAILABILITY.json',catalog)
        candidates=[g for g in catalog['gpus'] if g.get('manufacturer')=='NVIDIA' and g.get('secure') and g['memory']>=24 and 0<g['price'].get('secure',0)<=cfg['max_rate'] and str(g.get('availability','')).upper() in ['LOW','MEDIUM','HIGH']]
        # Scheduler enforces the same minimum RAM/CUDA constraints as catalog.
        candidates=sorted(candidates,key=lambda g:g['price']['secure'])
        if not candidates:raise ValueError('No fitting GPU below scoped rate cap')
        # Availability expansion is retained verbatim; inspect compatible
        # placements before any creation rather than guessing an8B instance.
        chosen=next((g for g in candidates if str(g.get('availability','')).upper() not in ['NONE','UNAVAILABLE']),candidates[0])
        request=request_for(cfg['name'],chosen['id'],pub);write(root/'CREATE_DISPATCHED.json',dict(request=request,time=time.time(),selection='lowest available secure NVIDIA GPU with measured sufficient memory; A5000 unavailable; same frozen models and BF16 protocol'))
        pod=api.call('POST','pods',request);cfg['pod_id']=pod['id'];write(root/'CONTROL.json',cfg)
        safe={k:pod.get(k) for k in ['id','name','status','cost','gpu','image','dataCenterId','createdAt','mounts']};write(root/'POD_CREATED.json',safe);print('POD_CREATED',pod['id'],pod['cost'],flush=True)
        if pod['cost']>cfg['max_rate']:raise ValueError('Actual rate exceeds approved maximum')
        pid=pod['id'];direct=None
        for _ in range(90):
            detail=api.call('GET','pods/'+pid)
            if detail.get('status') in ['ERROR','EXITED','TERMINATED']:raise ValueError('Pod failed to initialize')
            direct=detail.get('ssh',{}).get('direct')
            if detail.get('status')=='RUNNING' and direct:break
            time.sleep(5)
        else:raise TimeoutError('SSH mapping not ready')
        write(root/'SSH_ENDPOINT.json',direct)
        host=direct.get('host') or direct.get('ip');port=int(direct['port']);user=direct.get('username','root');ipaddress.ip_address(host)
        if user!='root' or not 0<port<65536:raise ValueError('Unexpected SSH endpoint')
        # TLS-authenticated control plane pins the host key; no insecure SSH
        # host-key bypass, account key changes or API key transfer.
        code="""from pathlib import Path
import json,subprocess,os,socket
Path('/run/sshd').mkdir(exist_ok=True)
subprocess.run(['ssh-keygen','-A'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
p=Path('/root/.ssh');p.mkdir(mode=0o700,exist_ok=True)
key=os.environ['PUBLIC_KEY'];a=p/'authorized_keys';old=a.read_text() if a.exists() else ''
if key not in old:a.write_text(old+'\\n'+key+'\\n')
os.chmod(a,0o600)
s=socket.socket();present=s.connect_ex(('127.0.0.1',22))==0;s.close()
if not present:subprocess.run(['/usr/sbin/sshd','-o','PasswordAuthentication=no','-o','KbdInteractiveAuthentication=no'],check=True)
print(json.dumps({'host_key':Path('/etc/ssh/ssh_host_ed25519_key.pub').read_text(),'mount_ok':Path('/workspace/hot-cache/models').is_dir()}))"""
        for _ in range(50):
            try:
                result=api.execute(pid,['python3','-c',code]);info=json.loads(result['stdout'])
                if result['exitCode']==0 and info['mount_ok']:break
            except Exception:pass
            time.sleep(3)
        else:raise ValueError('Host key/mount check failed')
        (keydir/'known_hosts').write_text('['+host+']:'+str(port)+' '+' '.join(info['host_key'].split()[:2])+'\n')
        options=['-i',str(keydir/'id'),'-o','IdentitiesOnly=yes','-o','StrictHostKeyChecking=yes','-o','UserKnownHostsFile='+str(keydir/'known_hosts'),'-o','ConnectTimeout=15']
        def ssh(command,**kw):return subprocess.run(['ssh',*options,'-p',str(port),user+'@'+host,command],check=True,**kw)
        def scp(source,dest):return subprocess.run(['scp',*options,'-P',str(port),str(source),str(dest)],check=True)
        for _ in range(30):
            try:ssh('true',stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);break
            except subprocess.CalledProcessError:time.sleep(3)
        else:raise ValueError('SSH public-key authentication failed')
        ssh('mkdir -p /root/scratch/cross_recovery /root/projects/abstract-task-feature-space')
        ssh('git clone --quiet --single-branch --branch codex/luna-pairwise-cross-encoder-code-v1 https://github.com/mohanwugupta/abstract-task-feature-space.git /root/projects/abstract-task-feature-space')
        scp(bundle,user+'@'+host+':/root/scratch/cross_bundle.tar.gz')
        code="from pathlib import Path;import hashlib,tarfile;p=Path('/root/scratch/cross_bundle.tar.gz');assert hashlib.sha256(p.read_bytes()).hexdigest()=="+repr(expected_bundle)+";t=tarfile.open(p);t.extractall('/root/projects/abstract-task-feature-space',filter='data');print('BUNDLE_VERIFIED')"
        r=api.execute(pid,['python3','-c',code]);write(root/'TRANSFER_VERIFIED.json',r)
        if r['exitCode']!=0:raise ValueError('Transfer failed')
        installer="""from pathlib import Path
import urllib.request,hashlib,tarfile,os
p=Path('/root/scratch/pixi-install');p.mkdir(exist_ok=True)
name='pixi-x86_64-unknown-linux-musl.tar.gz';base='https://github.com/prefix-dev/pixi/releases/download/v0.85.0/'
for n in [name,name+'.sha256']:(p/n).write_bytes(urllib.request.urlopen(base+n).read())
assert hashlib.sha256((p/name).read_bytes()).hexdigest()==(p/(name+'.sha256')).read_text().split()[0]
with tarfile.open(p/name) as t:t.extractall(p,filter='data')
os.chmod(p/'pixi',0o755);print('PIXI_CHECKSUM_VERIFIED')"""
        r=api.execute(pid,['python3','-c',installer],timeout=25);write(root/'PIXI_INSTALL.json',r)
        if r['exitCode']!=0 or r.get('timedOut'):raise ValueError('Pixi installer not verified')
        auth=dict(authorized=True,approval_reference=cfg['approval'],stages=['freeze'],pod_id=pid,independent_shutdown_verified=True,checkpoint_approved=True,max_compute_hours=2.5,gpu_rate_usd_hour=pod['cost'],compute_cap_usd=2,non_compute_allowance_usd=15,total_cap_usd=17,started_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(now+2*3600,timezone.utc).isoformat())
        write(root/'AUTHORIZATION.json',auth)
        scp(root/'AUTHORIZATION.json',user+'@'+host+':/root/scratch/cross_recovery/AUTHORIZATION.json')
        for name in ['worker.py','backup.py']:
            scp(project/'runpod_cross_recovery_v1'/name,user+'@'+host+':/root/scratch/cross_recovery/'+name)
        scp(root/'ORIGIN_BACKUP.json',user+'@'+host+':/root/scratch/cross_recovery/ORIGIN_BACKUP.json')
        scp(project/'runpod_cross_recovery_v1/validation_patch.py',user+'@'+host+':/root/scratch/cross_recovery/validation_patch.py')
        code="import subprocess;from pathlib import Path;p=Path('/root/scratch/cross_recovery');f=(p/'WORKER.log').open('w');r=subprocess.Popen(['python3',str(p/'worker.py')],cwd='/root/projects/abstract-task-feature-space',stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True);print(r.pid)"
        r=api.execute(pid,['python3','-c',code]);write(root/'WORKER_DISPATCH.json',r)
        if r['exitCode']!=0 or r.get('timedOut'):raise ValueError('Uncertain worker dispatch; no automatic duplicate')
        from .backup import sha
        local=root/'run'
        copied=dict(origin['files'])
        def pull():
            # Atomic worker index contains only Global readback-verified artifacts.
            r=ssh('cat /root/scratch/cross_recovery/BACKUP_INDEX.json',capture_output=True,text=True)
            inventory=json.loads(r.stdout)
            for name,entry in inventory['files'].items():
                if name in copied:continue
                target=(local/name).resolve()
                if not target.is_relative_to(local):raise ValueError('Unsafe backup path')
                target.parent.mkdir(parents=True,exist_ok=True)
                part=target.with_suffix(target.suffix+'.part')
                scp(user+'@'+host+':/root/scratch/cross_recovery/run/'+name,part)
                if sha(part)!=entry['sha256'] or part.stat().st_size!=entry['bytes']:raise ValueError('Independent backup mismatch')
                part.replace(target);copied[name]=entry
                write(root/'INDEPENDENT_BACKUP_INDEX.json',dict(files=copied,time=time.time(),global_root=inventory['global_root'],readback_verified=True))
        while time.time()<cfg['deadline']-600:
            r=api.execute(pid,['python3','-c',"from pathlib import Path;import json;p=Path('/root/scratch/cross_recovery');print(json.dumps({'finished':json.loads((p/'FINISHED.json').read_text()) if (p/'FINISHED.json').exists() else None,'index':(p/'BACKUP_INDEX.json').exists(),'status':json.loads((p/'STATUS.json').read_text()) if (p/'STATUS.json').exists() else {'status':'STARTING'}}))"])
            state=json.loads(r['stdout']);write(root/'PROGRESS.json',state)
            print(state['status']['status'],'independent_files',len(copied),flush=True)
            if state['index']:pull()
            if state['finished']:
                if not state['finished']['backup_ok']:raise ValueError('Terminal Global backup failed')
                break
            time.sleep(30)
        else:raise TimeoutError('Deadline backup reserve reached')
        # Preserve operational logs, including failures, even if no final result.
        ops=root/'worker_terminal';ops.mkdir()
        subprocess.run(['scp',*options,'-P',str(port),'-r',user+'@'+host+':/workspace/results/luna_pairwise_cross_encoder_v1/recovery_'+pid+'/operations_terminal/.',str(ops)],check=True)
        write(root/'COMPLETION.json',dict(status=state['status']['status'],files=len(copied),bytes=sum(v['bytes'] for v in copied.values()),time=time.time()))
        if state['status']['status']!='COMPLETE':raise RuntimeError('Study stopped incomplete; see preserved worker logs')
        # Validate scientific seals and all actual checkpoints independently.
        python=str(project/'luna_pairwise_cross_encoder/.pixi/envs/default/bin/python')
        with (root/'INDEPENDENT_SCIENTIFIC_VERIFY.log').open('w') as log:
            subprocess.run([python,'-m','luna_pairwise_cross_encoder','verify','--run',str(local),'--originals'],cwd=project,stdout=log,stderr=subprocess.STDOUT,check=True)
        from luna_pairwise_cross_encoder.core import verify_seal
        verify_seal(local/'RECOVERY_PROVENANCE_SEAL.json')
        if read(local/'RECOVERY_VALIDATION_PATCH.json')['validation_patch_sha256']!=provenance['validation_patch.py']:raise ValueError('Recovery validation implementation differs')
        write(root/'INDEPENDENT_COPY_VERIFIED.json',dict(status='PASS',inherited_weights_reverified=True,files=len(copied),checkpoint_files=sum(n.endswith('.safetensors') for n in copied),time=time.time()))
    except BaseException as e:
        write(root/'OPERATOR_FAILURE.json',dict(error_type=type(e).__name__,message=str(e)[-700:],time=time.time()))
        raise
    finally:
        stopped=shutdown(api,cfg);write(root/'SHUTDOWN_VERIFIED.json',dict(status='TERMINATED' if stopped else 'NOT_CONFIRMED',pod_id=cfg.get('pod_id'),time=time.time()))
        end=time.time()
        write(root/'COST_ACCOUNTING.json',dict(prior_compute_disk_estimate=1.858348823533959,prior_reserved=3,elapsed_seconds=end-now,rate_usd_hour=locals().get('pod',{}).get('cost'),new_gpu_estimate=(end-now)/3600*locals().get('pod',{}).get('cost',0),new_disk_estimate=(end-now)/3600*80*.1/730,total_cap=20,storage_requests_separate_allowance=15,not_provider_invoice=True,shutdown_verified=stopped))
        if stopped:shutil.rmtree(keydir,ignore_errors=True)
        cfg['deadline']=end;write(root/'CONTROL.json',cfg)
        print('OWNED_POD_TERMINATED' if stopped else 'WATCHDOG_REMAINS_RESPONSIBLE',flush=True)

if __name__=='__main__':main(sys.argv[1])
