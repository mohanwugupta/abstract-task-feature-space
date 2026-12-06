"""Offline manifests and independent backup validation, without secret handling.

Transfer model files only to an explicitly approved private HF destination or
independent controller disk. Global Volume alone is not a canonical backup.
"""
import argparse,os,platform
from pathlib import Path
from .core import *

def export_manifest(run):
    run=Path(run);verify_seal(run/'report/REPORT_SEAL.json');verify_seal(run/'predictions/PREDICTION_SEAL.json');members={}
    for root in ['selection','final','predictions','evaluation','report']:
        for p in (run/root).rglob('*'):
            if not p.is_file() or p.name.startswith('scratch_resume'):continue
            members[str(p.relative_to(run))]=dict(sha256=sha(p),bytes=p.stat().st_size)
    result=dict(status='SCIENCE_EXPORT_MANIFEST',files=members,bytes=sum(v['bytes'] for v in members.values()),checkpoint_files=sum(p.endswith('.safetensors') for p in members),code_hashes=code_hashes(),excludes='Transient optimizer/RNG scratch only; all immutable epoch weights, predictions, metrics and seals retained',needs_independent_durable_copy=True)
    freeze(run/'SCIENTIFIC_EXPORT_MANIFEST.json',result);return result

def verify_independent_copy(manifest,backup,out):
    if os.environ.get('RUNPOD_POD_ID'):raise ValueError('Run independent-copy verification on the external controller, not disposable Pod disk')
    backup=Path(backup).resolve()
    if str(backup).startswith('/workspace/'):raise ValueError('Global Volume cannot be the only backup')
    r=read(manifest)
    for name,entry in r['files'].items():
        p=(backup/name).resolve()
        if not p.is_relative_to(backup):raise ValueError('Unsafe artifact path')
        if sha(p)!=entry['sha256'] or p.stat().st_size!=entry['bytes']:raise ValueError('Independent backup differs: '+name)
    receipt=dict(status='PASS_INDEPENDENT_CONTROLLER_COPY',manifest_sha256=sha(manifest),destination=str(backup),host=platform.node(),files=len(r['files']),bytes=r['bytes'],checkpoint_files=r['checkpoint_files'],readback_verified=True)
    freeze(out,receipt);return receipt

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['manifest','verify-copy']);p.add_argument('--run',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--backup',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();offline()
    if a.stage=='manifest':
        if not a.run:p.error('manifest requires --run')
        r=export_manifest(a.run)
    else:
        if not all([a.manifest,a.backup,a.out]):p.error('verify-copy requires --manifest --backup --out')
        r=verify_independent_copy(a.manifest,a.backup,a.out)
    print(canonical(r))
