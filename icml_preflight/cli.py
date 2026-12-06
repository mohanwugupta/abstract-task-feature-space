"""Create-only, network-disabled pre-spend audit. Not a collection command."""
from .core import *
import argparse,sys,importlib.metadata,time

def seal(source,out):
    manifest=read(out/'model_agnostic_dataset/input_manifest.json')
    for relative,item in manifest['original_source_files'].items():
        if sha(source/relative)!=item['sha256']:raise ValueError('Source artifact changed during audit: '+relative)
    receipts=read(out/'FACTORIAL_RECEIPT_AUDIT.json')['receipt_hashes']
    for relative,expected in receipts.items():
        if sha(source/relative)!=expected:raise ValueError('Raw receipt drift: '+relative)
    code=Path(__file__).parent
    write(out/'FINAL_MANIFEST.json',dict(status='AUDIT_COMPLETE_NO_STUDY_AUTHORIZATION',code={p.name:sha(p) for p in sorted(code.glob('*')) if p.is_file()},outputs={str(p.relative_to(out)):dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted(out.rglob('*')) if p.is_file() and '__pycache__' not in p.parts},source_inputs_verified_unchanged=True,network_access='disabled in audit Python process',paid_spend_USD=0,shared_storage_mutation=False))

def clean(source,out):
    result=subprocess.run([sys.executable,'-I',str(Path(__file__).parent/'standalone.py'),'--source-root',str(source),'--out',str(out/'clean_replay')],capture_output=True,text=True,check=True)
    r=json.loads(result.stdout.strip().splitlines()[-1]);assert r['status']=='PASS' and r['isolated_interpreter'];write(out/'CLEAN_REPLAY_CHECK.json',dict(**r,command='python -I icml_preflight/standalone.py --source-root <explicit> --out <new>',stderr=result.stderr,scope='fresh isolated process using cached environment; not fresh package install; no encoder execution'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--source-root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();offline();source=a.source_root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    from .data import prepare
    from .replay import run as replay
    from .curves import run as curves
    from .graphs import run as graphs
    from .backend import fixtures
    from .provenance import run as provenance
    from .raw_factorial import run as raw
    from .budget import run as budget
    from .reports import run as reports
    from .plots import run as plots
    from .supplements import run as supplements
    from .curve_verification import run as verify_curves
    from .source_integrity import run as integrity
    plan=read(Path(__file__).parent/'PLAN.lock.json');write(out/'PLAN.lock.json',plan)
    try:
        integrity(source,out);d=prepare(source,out);replay(source,out,d);curves(source,out,d,plan);fixtures(source,out);provenance(source,out,d);raw(source,out,d);write(out/'GRAPH_AUDIT.json',graphs(out,d,plan));budget(source,out,d);clean(source,out);supplements(source,out);verify_curves(source,out);reports(source,out);plots(out);seal(source,out)
    except Exception as e:
        write(out/'FAILED_CLOSED.json',dict(error=repr(e),no_execution_authorized=True));raise
    print('Audit complete: DO NOT SPEND; see AUDIT_FINDINGS.md')
if __name__=='__main__':main()
