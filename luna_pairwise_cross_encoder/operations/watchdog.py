"""Independent controller: environment-only credential, exact owned-Pod shutdown."""
import argparse,json,os,time,urllib.request,urllib.error
from datetime import datetime,timezone
from pathlib import Path

def validate(cfg):
    import math
    if cfg.get('authorized') is not True or not cfg.get('approval_reference'):raise ValueError('Explicit new approval required')
    for k in ['gpu_rate_usd_hour','compute_cap_usd','non_compute_allowance_usd','total_cap_usd','max_compute_hours']:
        if type(cfg.get(k)) not in [int,float] or not math.isfinite(cfg[k]) or cfg[k]<0:raise ValueError('Finite budget required')
    if not 0<cfg['max_compute_hours']*cfg['gpu_rate_usd_hour']<=cfg['compute_cap_usd'] or cfg['compute_cap_usd']+cfg['non_compute_allowance_usd']>cfg['total_cap_usd']:raise ValueError('Unapproved budget liability')
    a=datetime.fromisoformat(cfg['started_utc']);b=datetime.fromisoformat(cfg['deadline_utc'])
    if a.utcoffset() is None or b.utcoffset() is None or not 0<(b-a).total_seconds()<=cfg['max_compute_hours']*3600:raise ValueError('Absolute window required')
    if not cfg.get('pod_id') or not cfg.get('pod_name'):raise ValueError('Exact owned Pod required')
    return b.timestamp()

class API:
    def __init__(self):
        self.key=os.environ.get('RUNPOD_API_KEY')
        if not self.key:raise ValueError('Supply RUNPOD_API_KEY through the controller environment, never a file')
    def call(self,method,path):
        r=urllib.request.Request('https://api.runpod.io/v2/'+path,method=method,headers={'Authorization':'Bearer '+self.key})
        try:
            with urllib.request.urlopen(r,timeout=30) as f:
                data=f.read();return json.loads(data) if data else {}
        except urllib.error.HTTPError as e:raise RuntimeError('RunPod HTTP '+str(e.code)) from None

def shutdown(api,cfg):
    pods=api.call('GET','pods')['pods']
    for p in pods:
        if p['id']==cfg['pod_id'] and p['name']==cfg['pod_name'] and p['status']!='TERMINATED':api.call('DELETE','pods/'+p['id'])
    pods=api.call('GET','pods')['pods']
    return not any(p['id']==cfg['pod_id'] and p['name']==cfg['pod_name'] and p['status']!='TERMINATED' for p in pods)

def main(config,out):
    cfg=json.loads(Path(config).read_text());deadline=validate(cfg);api=API()
    if os.environ.get('RUNPOD_POD_ID'):raise ValueError('Watchdog must run independently outside the paid Pod')
    while True:
        expired=time.time()>=deadline-90
        try:
            done=shutdown(api,cfg) if expired else False
            status=dict(status='TERMINATED' if done else 'SHUTDOWN_PENDING' if expired else 'ARMED',time_utc=datetime.now(timezone.utc).isoformat(),deadline_utc=cfg['deadline_utc'],pod_id=cfg['pod_id'])
        except Exception as exc:status=dict(status='RETRY',exception_type=type(exc).__name__,time=time.time())
        p=Path(out);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(status)+'\n');os.replace(tmp,p)
        if status['status']=='TERMINATED':return
        time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--out',required=True);a=p.parse_args();main(a.config,a.out)
