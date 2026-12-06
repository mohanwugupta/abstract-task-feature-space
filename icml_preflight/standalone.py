"""Run with python -I for isolated fresh-process historical reconstruction."""
import sys,argparse
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from icml_preflight.core import *
from icml_preflight.data import prepare
from icml_preflight.replay import run
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();offline();a.out.mkdir(parents=True,exist_ok=False);d=prepare(a.source_root.resolve(),a.out);r=run(a.source_root.resolve(),a.out,d);print(json.dumps(dict(status=r['status'],max_metric_error=r['max_metric_error'],isolated_interpreter=bool(sys.flags.isolated))))
