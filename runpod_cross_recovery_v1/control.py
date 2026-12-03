"""Cumulative $20 controller, one owned Pod, window strictly below24h."""
import math,time,json,sys
from pathlib import Path
from runpod_cross_smoke_ops_v1.control import API,write,owned,shutdown

def budget(c):
    for k in ['total_cap','prior_reserve','compute_cap','noncompute','hours','max_rate']:
        if type(c[k]) not in [int,float] or not math.isfinite(c[k]) or c[k]<0:raise ValueError('Finite scoped budget required')
    if c['total_cap']>20 or c['prior_reserve']<3 or c['prior_reserve']+c['compute_cap']+c['noncompute']>c['total_cap'] or not 0<c['hours']<=2.5 or not 0<c['hours']*c['max_rate']<=c['compute_cap']:raise ValueError('Cumulative budget or lab window exceeded')

def request_for(name,gpu,key):
    from runpod_cross_smoke_ops_v1.control import request_for as original
    r=original(name,gpu,key);r['disk']=80;return r

def watchdog(path):
    path=Path(path);api=API()
    while True:
        c=json.loads(path.read_text());budget(c)
        try:
            expired=time.time()>=c['deadline']-90;stopped=shutdown(api,c) if expired else False
            write(path.parent/'WATCHDOG.json',dict(status='TERMINATED' if stopped else 'SHUTDOWN_PENDING' if expired else 'ARMED',deadline=c['deadline'],time=time.time(),pod_id=c.get('pod_id')))
            if stopped:return
        except Exception as e:write(path.parent/'WATCHDOG.json',dict(status='RETRY',error_type=type(e).__name__,time=time.time()))
        time.sleep(10)
if __name__=='__main__':watchdog(sys.argv[1])
