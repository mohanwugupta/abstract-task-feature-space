import json,os,time,math,threading,sys
from pathlib import Path
from reward_model_baselines.operations.control import API as BaseAPI,write

class API(BaseAPI):
    def __init__(self):
        self.key=os.environ.get('RUNPOD_API_KEY')
        if not self.key:raise ValueError('Controller environment secret missing')
        self._lock=threading.Lock();self._last_request=0.

def budget(c):
    for k in ['total_cap','compute_cap','noncompute','hours','max_rate']:
        if type(c[k]) not in [int,float] or not math.isfinite(c[k]) or c[k]<0:raise ValueError('Finite scoped budget required')
    if c['total_cap']>5 or c['compute_cap']+c['noncompute']>c['total_cap'] or not 0<c['hours']*c['max_rate']<=c['compute_cap']:raise ValueError('User $5 cap exceeded')

def owned(p,c):return p.get('name')==c['name'] and (c.get('pod_id') is None or p.get('id')==c['pod_id'])
def shutdown(api,c):
    for p in api.call('GET','pods')['pods']:
        if owned(p,c) and p['status']!='TERMINATED':api.call('DELETE','pods/'+p['id'])
    return not any(owned(p,c) and p['status']!='TERMINATED' for p in api.call('GET','pods')['pods'])

def request_for(name,gpu,key):
    return dict(name=name,image=Path('/private/tmp/rm_image_digest.txt').read_text().strip(),cloud='SECURE',gpu=dict(id=gpu,count=1,minRamPerGpu=16,minVcpuCountPerGpu=4,minCudaVersion='12.8'),disk=40,mounts={'global':[dict(volumeId='cmubcjykw000007jkeffgf2jh',path='/workspace')]},ports=['22/tcp'],startSsh=True,env={'PUBLIC_KEY':key},cmd=['sleep','infinity'])

def watchdog(path):
    path=Path(path);api=API()
    while True:
        c=json.loads(path.read_text());budget(c)
        try:
            expired=time.time()>=c['deadline']-90
            stopped=shutdown(api,c) if expired else False
            write(path.parent/'WATCHDOG.json',dict(status='TERMINATED' if stopped else 'SHUTDOWN_PENDING' if expired else 'ARMED',deadline=c['deadline'],time=time.time(),pod_id=c.get('pod_id')))
            if stopped:return
        except Exception as e:write(path.parent/'WATCHDOG.json',dict(status='RETRY',error_type=type(e).__name__,time=time.time()))
        time.sleep(10)

if __name__=='__main__':watchdog(sys.argv[1])
