"""python -m utility_luna_transfer {audit,transfer,refit,preflight,generate,production,report,verify}"""
import argparse
import json
from . import inputs,workflow,generation


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('stage',choices=['audit','transfer','refit','preflight','generate','production','report','verify']);p.add_argument('--execute-live',action='store_true');p.add_argument('--workers',type=int,default=8);a=p.parse_args()
    if a.stage=='verify':
        from .production import verify
        print(json.dumps(verify(),indent=2));return
    if a.stage=='report':
        from .report import write_report
        write_report();return
    d=workflow.audit()
    if a.stage=='audit':print('Phase 0 passed');return
    if a.stage in ('transfer','refit'):
        workflow.phase1(d)
        if a.stage=='refit':workflow.phase2(d)
        return
    workflow.gate('PHASE2_SEAL.json');jobs,spec=generation.prepare(d)
    if a.stage in ('preflight','generate'):
        pf=generation.preflight(jobs,network=a.execute_live)
        print(json.dumps({k:v for k,v in pf.items() if k!='bounds'},indent=2))
        if a.stage=='generate':generation.execute(jobs,pf,live=a.execute_live,workers=a.workers)
    elif a.stage=='production':
        from .production import run
        run(d)


if __name__=='__main__':main()
