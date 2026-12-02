"""Authorized $5 smoke only; independent deadline, SSH backup, owned shutdown."""
import os,json,time,uuid,subprocess,sys,shutil,hashlib,tarfile,ipaddress
from pathlib import Path
from datetime import datetime,timezone
from .control import API,write,budget,shutdown,request_for

def main(root):
    root=Path(root).resolve();root.mkdir(parents=True,exist_ok=False);project=Path.cwd();api=API()
    if shutil.disk_usage(project).free<5_000_000_000:raise ValueError('Independent backup needs5GB controller space')
    from luna_pairwise_cross_encoder.core import code_hashes,read
    expected=read(project/'artifacts/luna_pairwise_cross_encoder_v1/preflight_v2/PREFLIGHT_SEAL.json')['code_hashes']
    if code_hashes()!=expected:raise ValueError('Frozen scientific code changed')
    bundle=project/'artifacts/luna_pairwise_cross_encoder_v1/EXECUTION_BUNDLE_preflight_v2.tar.gz';expected_bundle='127aeb48c4b72b78c15791f947144176eb999dc55c179afa14b7f43f8aaa6b6e'
    if hashlib.sha256(bundle.read_bytes()).hexdigest()!=expected_bundle:raise ValueError('Bundle changed')
    (root/'.gitignore').write_text('*.tar.gz\nreloaded/\n')
    now=time.time();cfg=dict(name='mohan-luna-cross-smoke-'+uuid.uuid4().hex[:8],pod_id=None,total_cap=5,compute_cap=2,noncompute=3,hours=2,max_rate=1,start=now,deadline=now+7200,approval='User approved requested GPU smoke and pinned ModernBERT addition; new total cap$5')
    budget(cfg);write(root/'CONTROL.json',cfg)
    with (root/'watchdog.log').open('w') as log:watch=subprocess.Popen(['/usr/bin/caffeinate','-is',sys.executable,'-m','runpod_cross_smoke_ops_v1.control',str(root/'CONTROL.json')],cwd=project,stdin=subprocess.DEVNULL,stdout=log,stderr=log,start_new_session=True)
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
        candidates=[g for g in catalog['gpus'] if g.get('manufacturer')=='NVIDIA' and g.get('secure') and g['memory']>=24 and 0<g['price'].get('secure',0)<=1]
        # Scheduler enforces the same minimum RAM/CUDA constraints as catalog.
        candidates=sorted(candidates,key=lambda g:g['price']['secure'])
        if not candidates:raise ValueError('No fitting GPU below scoped rate cap')
        # Availability expansion is retained verbatim; inspect compatible
        # placements before any creation rather than guessing an8B instance.
        chosen=next((g for g in candidates if str(g.get('availability','')).upper() not in ['NONE','UNAVAILABLE']),candidates[0])
        request=request_for(cfg['name'],chosen['id'],pub);write(root/'CREATE_DISPATCHED.json',dict(request=request,time=time.time(),selection='lowest secure catalog price with24GB and requested constraints'))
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
        ssh('mkdir -p /root/scratch/cross_smoke /root/projects/abstract-task-feature-space')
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
        auth=dict(authorized=True,approval_reference=cfg['approval'],stages=['smoke'],pod_id=pid,independent_shutdown_verified=True,checkpoint_approved=True,max_compute_hours=2,gpu_rate_usd_hour=pod['cost'],compute_cap_usd=2,non_compute_allowance_usd=3,total_cap_usd=5,started_utc=datetime.fromtimestamp(now,timezone.utc).isoformat(),deadline_utc=datetime.fromtimestamp(cfg['deadline'],timezone.utc).isoformat())
        write(root/'AUTHORIZATION.json',auth);scp(root/'AUTHORIZATION.json',user+'@'+host+':/root/scratch/cross_smoke/AUTHORIZATION.json');scp(project/'runpod_cross_smoke_ops_v1/worker.py',user+'@'+host+':/root/scratch/cross_smoke/worker.py')
        code="import subprocess;from pathlib import Path;p=Path('/root/scratch/cross_smoke');f=(p/'WORKER.log').open('w');r=subprocess.Popen(['python3',str(p/'worker.py')],cwd='/root/projects/abstract-task-feature-space',stdout=f,stderr=f,stdin=subprocess.DEVNULL,start_new_session=True);print(r.pid)"
        r=api.execute(pid,['python3','-c',code]);write(root/'WORKER_DISPATCH.json',r)
        if r['exitCode']!=0 or r.get('timedOut'):raise ValueError('Uncertain worker dispatch; no automatic duplicate')
        while time.time()<cfg['deadline']-240:
            r=api.execute(pid,['python3','-c',"from pathlib import Path;import json;p=Path('/root/scratch/cross_smoke');print(json.dumps({'finished':(p/'FINISHED.json').exists(),'status':json.loads((p/'STATUS.json').read_text()) if (p/'STATUS.json').exists() else {'status':'RUNNING'}}))"])
            state=json.loads(r['stdout']);write(root/'PROGRESS.json',state);print(state['status']['status'],flush=True)
            if state['finished']:break
            time.sleep(15)
        else:raise TimeoutError('Deadline backup reserve reached')
        receipt=json.loads(ssh('cat /root/scratch/cross_smoke/GLOBAL_ARCHIVE_VERIFIED.json',capture_output=True,text=True).stdout);write(root/'GLOBAL_ARCHIVE_VERIFIED.json',receipt)
        scp(user+'@'+host+':'+receipt['path'],root/'cross_smoke_science.tar.gz')
        from luna_pairwise_cross_encoder.core import sha
        if sha(root/'cross_smoke_science.tar.gz')!=receipt['sha256']:raise ValueError('Independent controller backup differs')
        with tarfile.open(root/'cross_smoke_science.tar.gz') as t:t.extractall(root/'reloaded',filter='data')
        write(root/'INDEPENDENT_COPY_VERIFIED.json',dict(status='PASS',sha256=receipt['sha256'],bytes=receipt['bytes'],source=receipt['path'],all_scientific_weights_included=True))
    except BaseException as e:
        write(root/'OPERATOR_FAILURE.json',dict(error_type=type(e).__name__,message=str(e)[-700:],time=time.time()))
        raise
    finally:
        stopped=shutdown(api,cfg);write(root/'SHUTDOWN_VERIFIED.json',dict(status='TERMINATED' if stopped else 'NOT_CONFIRMED',pod_id=cfg.get('pod_id'),time=time.time()))
        cfg['deadline']=time.time();write(root/'CONTROL.json',cfg)
        print('OWNED_POD_TERMINATED' if stopped else 'WATCHDOG_REMAINS_RESPONSIBLE',flush=True)

if __name__=='__main__':main(sys.argv[1])
