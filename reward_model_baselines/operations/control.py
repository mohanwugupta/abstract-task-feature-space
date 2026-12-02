"""Pilot-only Runpod control. Secrets stay on the local controller."""
import json,time,os,sys,urllib.request,urllib.error,threading
import math
from pathlib import Path

def write(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');os.replace(tmp,path)

def validate_plan(cfg):
    if not all(type(cfg.get(k)) in (int,float) and math.isfinite(cfg[k]) and cfg[k]>=0 for k in ['total_budget','compute_hours','max_gpu_rate','non_compute_liability','deadline_epoch','start_epoch']):raise ValueError('Finite budget/window required')
    if not 0<cfg['total_budget']<=20 or cfg['max_gpu_rate']<=0 or cfg['compute_hours']<=0:raise ValueError('Invalid authorized limit')
    if cfg['compute_hours']*cfg['max_gpu_rate']+cfg['non_compute_liability']>cfg['total_budget']:raise ValueError('Total liability exceeds approval')
    if not 0<cfg['deadline_epoch']-cfg['start_epoch']<=cfg['compute_hours']*3600:raise ValueError('Absolute deadline exceeds budgeted runtime')

class API:
    def __init__(self,envfile):
        self.key=None
        self._lock=threading.Lock();self._last_request=0.
        for line in Path(envfile).read_text().splitlines():
            s=line.strip().removeprefix('export ')
            if '=' in s and s.split('=',1)[0].strip()=='RUNPOD_API_KEY':self.key=s.split('=',1)[1].strip().strip(chr(34)+chr(39))
        if not self.key:raise ValueError('Missing Runpod credential')
    def call(self,method,path,data=None):
        req=urllib.request.Request('https://api.runpod.io/v2/'+path,method=method,headers={'Authorization':'Bearer '+self.key,'Content-Type':'application/json'},data=None if data is None else json.dumps(data).encode())
        for attempt in range(6):
            with self._lock:
                time.sleep(max(0.,1.5-(time.monotonic()-self._last_request)));self._last_request=time.monotonic()
            try:
                with urllib.request.urlopen(req,timeout=45) as r:
                    b=r.read();return json.loads(b) if b else {}
            except urllib.error.HTTPError as e:
                if e.code!=429 or attempt==5:raise RuntimeError('Runpod HTTP '+str(e.code)) from None
                # A rate-limit rejection did not dispatch work. Never retry
                # timed-out creation/exec calls or other uncertain responses.
                try:pause=float(e.headers.get('Retry-After',20))
                except ValueError:pause=20.
                time.sleep(min(45.,max(2.,pause)))
    def execute(self,pod,argv,timeout=20):
        # The REST API caps each argv element at 4096 characters.
        if len(argv)==3 and argv[:2]==['python3','-c'] and len(argv[2])>3500:
            code=argv[2];argv=['python3','-c','import sys;exec("".join(sys.argv[1:]))']+[code[i:i+3500] for i in range(0,len(code),3500)]
        if len(argv)>256 or any(len(s)>4096 for s in argv):raise ValueError('Remote argv limit exceeded')
        return self.call('POST','pods/'+pod+'/exec',dict(command=argv,timeoutSeconds=timeout))

def owned(pod,cfg):
    return pod.get('name')==cfg['name'] and (not cfg.get('pod_id') or pod.get('id')==cfg['pod_id'])

def shutdown(api,cfg):
    pods=api.call('GET','pods')['pods'];found=[p for p in pods if owned(p,cfg)]
    for pod in found:
        api.call('DELETE','pods/'+pod['id'])
    remaining=api.call('GET','pods')['pods']
    return not any(owned(p,cfg) and p['status']!='TERMINATED' for p in remaining)

def watchdog(config):
    config=Path(config);cfg=json.loads(config.read_text());api=API(cfg['envfile']);record=config.parent/'WATCHDOG.json'
    validate_plan(cfg)
    while True:
        cfg=json.loads(config.read_text());expired=time.time()>=cfg['deadline_epoch']
        try:
            pods=api.call('GET','pods')['pods']
            if expired:
                done=shutdown(api,cfg);write(record,dict(status='TERMINATED' if done else 'TERMINATION_PENDING',time=time.time(),deadline=cfg['deadline_epoch']))
                if done:return
            else:write(record,dict(status='ARMED',time=time.time(),deadline=cfg['deadline_epoch'],owned_pods=sum(owned(p,cfg) for p in pods)))
        except Exception as exc:write(record,dict(status='RETRY',error_type=type(exc).__name__,time=time.time()))
        time.sleep(10)

if __name__=='__main__':watchdog(sys.argv[1])
