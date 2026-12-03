"""Explicit post-study checkpoint retention; never edit historical scientific seals."""
import json,hashlib,tarfile,os
from pathlib import Path

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def selected_keys(selection,finals,weights):
    keep=set()
    if set(selection['chosen'])!={'independent','cross'}:raise ValueError('Unexpected architectures')
    for arch,v in selection['chosen'].items():
        if v['architecture']!=arch:raise ValueError('Inconsistent selection')
        for fold in range(5):keep.add(f"selection/{arch}_fold{fold}_lr{v['learning_rate']:g}/epoch_{v['epoch']}/weights.safetensors")
    if len(finals['rows'])!=6:raise ValueError('Expected six final fits')
    if {(v['architecture'],v['seed']) for v in finals['rows']}!={(a,s) for a in ['independent','cross'] for s in [20261202,20261203,20261204]}:raise ValueError('Unexpected final identities')
    for v in finals['rows']:
        if v['epoch']!=selection['chosen'][v['architecture']]['epoch']:raise ValueError('Final epoch mismatch')
        keep.add(v['path']+f"/epoch_{v['epoch']}/weights.safetensors")
    if len(keep)!=16 or not keep.issubset(weights):raise ValueError('Retained checkpoint coverage differs')
    return keep

def guard(p,entry):
    p=Path(p)
    if p.is_symlink() or not p.is_file() or p.stat().st_size!=entry['bytes'] or sha(p)!=entry['sha256']:raise ValueError('Checkpoint/archive differs: '+str(p))

def metadata_archive(source,target):
    if Path(target).exists():raise ValueError('Preserve existing metadata archive')
    kept=[];removed=[]
    with tarfile.open(source,'r:gz') as old,tarfile.open(target,'w:gz') as new:
        for member in old:
            if not member.isfile():continue
            if member.name.endswith('.safetensors'):
                removed.append(dict(name=member.name,bytes=member.size));continue
            if 'scratch_resume' in Path(member.name).name:raise ValueError('Unexpected mutable scratch in original archive')
            f=old.extractfile(member);new.addfile(member,f);kept.append(member.name)
    with tarfile.open(target) as check:
        if any(m.name.endswith('.safetensors') for m in check):raise ValueError('Weights remain in metadata archive')
    return dict(path=str(target),sha256=sha(target),bytes=Path(target).stat().st_size,metadata_members=kept,omitted_weights=removed)

def verify_retained(plan):
    run=Path(plan['canonical_local_run']);manifest=plan['delivery_manifest'];keys=set(plan['keep_keys'])
    for key in keys:guard(run/key,manifest['weights'][key])
    for key in set(manifest['weights'])-keys:
        if (run/key).exists():raise ValueError('Pruned canonical weight still present')
    # Every original nonweight scientific artifact remains byte-identical.
    for name,entry in manifest['files'].items():guard(run.parent/name,entry)
    return dict(status='PASS_RETENTION_AWARE_VERIFICATION',retained_checkpoints=len(keys),intentionally_pruned_checkpoints=len(manifest['weights'])-len(keys),nonweight_artifacts_verified=len(manifest['files']),historical_seals_unchanged=True,legacy_full_weight_verifier_expected_to_fail_on_pruned_epochs=True)

def prune_local(plan):
    root=Path(plan['local_scope']).resolve();run=Path(plan['canonical_local_run']).resolve()
    # All keepers must pass BEFORE the first deletion.
    for key in plan['keep_keys']:guard(run/key,plan['delivery_manifest']['weights'][key])
    cached={}
    for row in plan['local_remove']:
        p=Path(row['path'])
        if p.is_symlink() or not p.resolve().is_relative_to(root) or p.resolve().is_relative_to(run) and str(p.relative_to(run)) in plan['keep_keys']:raise ValueError('Unsafe removal')
        st=p.stat();inode=(st.st_dev,st.st_ino)
        if inode not in cached:guard(p,row);cached[inode]=row['sha256']
        elif cached[inode]!=row['sha256']:raise ValueError('Hardlink hash conflict')
    for row in plan['local_archives']:
        guard(row['path'],row);guard(row['metadata_only']['path'],row['metadata_only'])
    for row in plan['local_remove']:Path(row['path']).unlink()
    for row in plan['local_archives']:Path(row['path']).unlink()
    return verify_retained(plan)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description='Read-only retention-aware scientific verification; preserves historical seals')
    p.add_argument('--plan',type=Path,required=True);p.add_argument('--run',type=Path)
    a=p.parse_args();plan=json.loads(a.plan.read_text())
    if a.run:plan['canonical_local_run']=str(a.run.resolve())
    print(json.dumps(verify_retained(plan),indent=2))
