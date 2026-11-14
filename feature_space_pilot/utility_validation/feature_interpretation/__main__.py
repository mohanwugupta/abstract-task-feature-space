"""Offline frozen-model interpretation; every stage is explicit and replayable."""
import argparse
import json
from pathlib import Path

from .audit import read,audit,verify
from .annotation import draft,seal,verify_seal


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','draft','seal','contributions','classes','topic','review','figure','report','verify','replay']);p.add_argument('--config',default='configs/utility_feature_interpretation_v1.json');a=p.parse_args();c=read(a.config)
    if a.stage=='audit':r=audit(c)
    elif a.stage=='draft':
        if (Path(c['output_root'])/'semantic/annotation_seal.json').exists():raise ValueError('Semantic labels frozen; draft development is closed')
        r=draft(c)
    elif a.stage=='seal':r=seal(c)
    elif a.stage=='contributions':
        from .contributions import run
        r=run(c)
    elif a.stage=='classes':
        from .analysis import summarize
        r=summarize(c)
    elif a.stage=='topic':
        from .analysis import topic_and_within
        r=topic_and_within(c)
    elif a.stage=='review':
        from .review import run
        r=run(c)
    elif a.stage in ('figure','report'):
        from .report import figure,report
        r=figure(c)
        if a.stage=='report':r.update(report(c))
    elif a.stage=='verify':r=dict(preservation=verify(c),semantic=verify_seal(c),api_calls=0)
    else:
        from .replay import run
        r=run(c)
    print(json.dumps(r,indent=2))


if __name__=='__main__':main()
