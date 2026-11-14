"""Explicit offline stages. Utility-free stages execute under a read guard."""
import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from ..feature_interpretation.audit import read
from .inputs import audit,source_paths,semantic_guard
from .preservation import verify_preservation
from .discovery import groups,cluster,bootstrap
from .semantic import packets,seal,verify_seal


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=['audit','groups','cluster','bootstrap','packets','seal','attribute','report','verify','replay'])
    p.add_argument('--config',default='configs/utility_spherical_feature_clusters_v1.json');a=p.parse_args();c=read(a.config)
    with threadpool_limits(limits=1):
        if a.stage=='audit':r=audit(c)
        elif a.stage in {'groups','cluster','bootstrap','packets','seal'}:
            root=Path(c['output_root']);allowed=[*source_paths(c).values(),*root.rglob('*'),root/'semantic/reporting_plan.json',root/'semantic_cluster_seal.json']
            with semantic_guard(allowed):r={'groups':groups,'cluster':cluster,'bootstrap':bootstrap,'packets':packets,'seal':seal}[a.stage](c)
        elif a.stage=='attribute':
            from .attribution import run
            r=run(c)
        elif a.stage=='report':
            from .report import run
            r=run(c)
        elif a.stage=='verify':r=dict(preservation=verify_preservation(c),semantic_seal=verify_seal(c)['sealed_at'])
        else:
            from .replay import run
            r=run(c)
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
