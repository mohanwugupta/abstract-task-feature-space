"""Explicit stage commands; paid stages always require a matching preflight."""
import argparse
import json
from pathlib import Path

from .core import read
from . import live, semantic


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['audit','measurement','availability','plan-screen','preflight','execute','plan-review','plan-review-second','annotate','select','plan-development','plan-prose','segment-prose','build','develop','freeze','plan-validation','predict','score','appendix','replay'])
    parser.add_argument('--config',default='configs/utility_method_appendix_v2.json')
    parser.add_argument('--stage',default='screening')
    parser.add_argument('--jobs')
    parser.add_argument('--preflight-hash')
    parser.add_argument('--execute-live',action='store_true')
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args(); c=read(args.config); out=Path(c['output_root'])
    if args.command=='audit':
        from .audit import audit
        result=audit(c)
    elif args.command=='measurement':
        from .audit import measurement
        result=measurement(c)
    elif args.command=='availability':
        if not args.execute_live: parser.error('availability requires --execute-live for credential access')
        result=live.availability(c)
    elif args.command=='plan-screen':
        semantic.freeze_rubric(c); result={'n_jobs':len(semantic.screening_jobs(c))}
    elif args.command=='preflight':
        p=live.preflight(c,args.stage,read(args.jobs)); result={k:p[k] for k in ('hash','n_jobs','upper_bound_usd','before')}
    elif args.command=='execute':
        p=read(out/'budget/preflights'/args.preflight_hash/'preflight.json')
        r=live.execute(c,p,execute_live=args.execute_live,preflight_hash=args.preflight_hash,workers=args.workers)
        result={'completed':len(r)}
    else:
        from .workflow import command
        result=command(c,args)
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
