"""All experiment stages are offline/local; this CLI never provisions a Pod."""
import argparse,json
from pathlib import Path
from .core import DEFAULT,ROOT,offline

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['prepare','preflight','plan','verify','bundle','score','fit','evaluate','report'])
    p.add_argument('--prepared',type=Path,default=DEFAULT);p.add_argument('--out',type=Path);p.add_argument('--run',type=Path,default=ROOT/'artifacts/reward_model_outcome_scoring_v1/live_v1')
    p.add_argument('--fitdir',type=Path);p.add_argument('--model');p.add_argument('--checkpoint',type=Path);p.add_argument('--scope',choices=['pilot','full']);p.add_argument('--authorization',type=Path)
    p.add_argument('--without-originals',action='store_true',help='Verify sealed prepared inputs on a different host; does not claim raw-source recheck')
    a=p.parse_args();offline()
    if a.stage=='prepare':
        from .build_roster import prepare
        from .preflight import reference_extension
        r=prepare(a.prepared);reference_extension(a.prepared)
    elif a.stage=='preflight':
        from .preflight import report
        r=report(a.prepared)
    elif a.stage in ['verify','bundle','plan']:
        from .verify import verify,bundle,plan
        if a.stage=='verify':r=verify(a.prepared,originals=not a.without_originals)
        elif a.stage=='plan':r=plan(a.prepared,a.out or a.prepared)
        else:
            if not a.out:p.error('bundle requires --out <new-path.tar.gz>')
            r=bundle(a.prepared,a.out)
    elif a.stage=='score':
        from .score_outcomes import score
        if not a.model or not a.checkpoint or not a.scope:p.error('score requires --model, --checkpoint and --scope')
        r=score(a.prepared,a.run,a.model,a.checkpoint,a.scope,a.authorization)
    elif a.stage=='fit':
        from .fit_calibration import fit
        r=fit(a.prepared,a.run,a.out or a.run/'fit')
    elif a.stage=='evaluate':
        from .evaluate import evaluate
        r=evaluate(a.prepared,a.fitdir or a.run/'fit',a.out or a.run/'evaluation')
    else:
        from .reports import report
        r=report(a.prepared,a.fitdir or a.run/'fit',a.run/'evaluation',a.out or a.run/'report')
    print(json.dumps(r,ensure_ascii=False,indent=2,default=str))

if __name__=='__main__':main()
