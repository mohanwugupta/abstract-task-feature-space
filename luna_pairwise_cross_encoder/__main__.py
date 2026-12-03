"""Offline audit/analysis or explicitly authorized RunPod training; no provisioning."""
import argparse,json
from pathlib import Path
from .core import DEFAULT,ROOT,offline,freeze,assert_locked_runtime

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['audit','preflight','bundle','smoke','select','final-fit','freeze','evaluate','report','verify']);p.add_argument('--prepared',type=Path,default=DEFAULT);p.add_argument('--run',type=Path,default=ROOT/'artifacts/luna_pairwise_cross_encoder_v1/live_v1');p.add_argument('--snapshot',type=Path);p.add_argument('--authorization',type=Path);p.add_argument('--microbatch',type=int,choices=[1,2,4,8,16]);p.add_argument('--out',type=Path);p.add_argument('--originals',action='store_true');a=p.parse_args();offline()
    assert_locked_runtime()
    if a.stage in ['smoke','select','final-fit','freeze']:
        if not a.snapshot or not a.authorization:p.error('Real GPU stages require --snapshot and --authorization; no unpaid weights or paid launch implied')
        if a.microbatch is not None:freeze(a.run/'ENGINEERING_CONFIG.json',dict(microbatch_edges=a.microbatch,effective_batch_edges=16))
    if a.stage=='audit':
        from .data_contract import audit
        r=audit(a.prepared)
    elif a.stage in ['preflight','bundle']:
        from .preflight import preflight,bundle
        if a.stage=='bundle' and not a.out:p.error('bundle requires --out <new file>')
        r=preflight(a.prepared) if a.stage=='preflight' else bundle(a.prepared,a.out)
    elif a.stage=='smoke':
        from .smoke import smoke
        r=smoke(a.prepared,a.run,a.snapshot,a.authorization)
    elif a.stage in ['select','final-fit']:
        from .train import select,final_fit
        r=(select if a.stage=='select' else final_fit)(a.prepared,a.run,a.snapshot,a.authorization)
    elif a.stage=='freeze':
        from .freeze import freeze_predictions
        r=freeze_predictions(a.prepared,a.run,a.snapshot,a.authorization)
    elif a.stage=='evaluate':
        from .evaluate import evaluate
        r=evaluate(a.prepared,a.run)
    elif a.stage=='report':
        from .report import report
        r=report(a.prepared,a.run)
    else:
        from .verify import verify
        r=verify(a.prepared,a.run if a.run.exists() else None,a.originals)
    print(json.dumps(r,indent=2,ensure_ascii=False,default=str))

if __name__=='__main__':main()
