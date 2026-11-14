"""Explicit offline commands; live work always requires a fresh approval file."""
import argparse
from pathlib import Path
import json

from .common import read,native


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',default='configs/utility_engineering_luna_replication_v1.json')
    sub=p.add_subparsers(dest='command',required=True)
    for name in ['prepare','identity','preflight','historical','report','verify','reconcile','seal']:
        sub.add_parser(name)
    for name in ['pilot','run']:
        q=sub.add_parser(name);q.add_argument('--live',action='store_true',required=True);q.add_argument('--approval',required=True)
    return p


def main(argv=None):
    args=parser().parse_args(argv);config=read(args.config)
    from . import audit
    if args.command=='prepare':result=audit.prepare(config)
    elif args.command=='verify':
        from .report import verify_manifest
        result=dict(preservation=audit.verify(config),phase0_manifest=verify_manifest(config))
    elif args.command=='identity':
        from .identity import discover
        result=discover(config);result={k:v for k,v in result.items() if k not in {'catalog_raw_body','retrievals'}}
    elif args.command=='preflight':
        from .preflight import run
        audit.verify(config);result=run(config)
    elif args.command=='historical':
        from .historical import run
        audit.verify(config);result=run(config)
    elif args.command=='report':
        from .report import run
        audit.verify(config);result=run(config)
    elif args.command=='reconcile':
        from .reconcile import run
        result=run(config)
    elif args.command=='seal':
        from .report import seal
        result=seal(config)
    else:
        from .engine import pilot,run
        audit.verify(config)
        if (Path(config['output_root'])/'PHASE0_MANIFEST.json').exists():
            raise ValueError('Phase 0 record is closed. Use a new versioned output_root/run_id and obtain approval for that configuration; preserve this record.')
        result=(pilot if args.command=='pilot' else run)(config,read(args.approval))
    print(json.dumps(native(result),indent=2,allow_nan=False))


if __name__=='__main__':main()
