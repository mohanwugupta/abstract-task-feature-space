"""Immutable sealed-epoch backups; no partial epoch or mutable optimizer copies."""
import hashlib,json,shutil
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''):h.update(b)
    return h.hexdigest()

def sync_sealed(run,dest,index,final=False):
    run,dest=map(Path,[run,dest]);index=dict(index);files=set()
    for seal in run.glob('**/EPOCH_SEAL.json'):
        seal_name=str(seal.relative_to(run))
        if seal_name in index:continue
        data=json.loads(seal.read_text());files.add(seal)
        for name,expected in data['files'].items():
            p=(seal.parent/name).resolve()
            if not p.is_relative_to(run.resolve()) or sha(p)!=expected:raise ValueError('Sealed epoch mismatch')
            files.add(p)
    if final:
        files.update(p for p in run.rglob('*') if p.is_file() and not p.name.startswith('scratch_resume') and '.part' not in p.name and not (p.suffix=='.safetensors' and not (p.parent/'EPOCH_SEAL.json').exists()))
    for p in sorted(files):
        name=str(p.resolve().relative_to(run.resolve()))
        if name in index:continue
        expected=sha(p);target=dest/name;target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            if sha(target)!=expected:raise ValueError('Preserve existing mismatched backup')
        else:shutil.copyfile(p,target)
        if sha(target)!=expected:raise ValueError('Global readback mismatch')
        index[name]=dict(sha256=expected,bytes=p.stat().st_size)
    return index
