import argparse
import json

from ..feature_interpretation.audit import read
from .pipeline import prepare,code,seal,analyze,verify_seal
from .preservation import verify_preservation


def main():
    p=argparse.ArgumentParser(description='Offline, versioned taxonomy amendment; no predictive changes.')
    p.add_argument('stage',choices=['prepare','code','seal','analyze','report','verify'])
    p.add_argument('--config',default='configs/utility_taxonomy_amendment_v2.json')
    args=p.parse_args();c=read(args.config)
    if args.stage=='analyze':verify_preservation(c['output_root'])
    if args.stage=='report':
        from .report import report
        r=report(c)
    elif args.stage=='verify':r=dict(preservation=verify_preservation(c['output_root']),semantic=verify_seal(c['output_root']))
    else:r={'prepare':prepare,'code':code,'seal':seal,'analyze':analyze}[args.stage](c)
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
