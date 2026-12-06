"""Remove only explicitly authorized, hash-matched project checkpoint objects."""
from pathlib import Path
import json,shutil,time
from retention import guard,sha
WORK=Path('/tmp/luna_retention');DEST=Path('/workspace/results/luna_pairwise_cross_encoder_v1/retention_v1')
def save(name,data):
    p=WORK/name;q=p.with_suffix('.part');q.write_text(json.dumps(data,indent=2)+'\n');q.replace(p)
def main():
    plan=json.loads((WORK/'PLAN.json').read_text());scope=Path('/workspace/results/luna_pairwise_cross_encoder_v1')
    assert len(plan['global_keep'])==16 and len(plan['global_remove'])==52
    assert {r['key'] for r in plan['global_keep']}==set(plan['keep_keys'])
    paths=[Path(r['path']) for r in plan['global_keep']+plan['global_remove']]
    assert len(set(paths))==68
    for p in paths+[Path(plan['global_archive']['path'])]:
        if p.is_symlink() or not p.resolve().is_relative_to(scope):raise ValueError('Out-of-scope permanent path')
    DEST.mkdir(parents=True,exist_ok=True)
    if (DEST/'PRUNING_RECEIPT.json').exists():raise ValueError('Already executed; no silent repeat')
    # Preserve the complete approved plan and original metadata before deletion.
    shutil.copyfile(WORK/'PLAN.json',DEST/'PLAN.json')
    shutil.copyfile(WORK/'remote_worker.py',DEST/'remote_worker.py')
    for group in ['global_keep','global_remove']:
        for i,row in enumerate(plan[group]):
            save('STATUS.json',dict(status='VERIFYING_'+group.upper(),checked=i,total=len(plan[group]),time=time.time()))
            guard(row['path'],row)
    original=plan['global_archive'];guard(original['path'],original)
    metadata=WORK/'SMOKE_METADATA_ONLY_v1.tar.gz';guard(metadata,original['metadata_only'])
    target=DEST/metadata.name
    if target.exists():guard(target,original['metadata_only'])
    else:shutil.copyfile(metadata,target)
    guard(target,original['metadata_only'])
    verified=dict(status='ALL_PREDELETE_GUARDS_PASSED',kept=plan['global_keep'],pruned=plan['global_remove'],archive_original_sha256=original['sha256'],preserved_metadata_archive=dict(path=str(target),sha256=sha(target)),time=time.time())
    (DEST/'PREDELETE_VERIFIED.json').write_text(json.dumps(verified,indent=2)+'\n')
    for row in plan['global_remove']:Path(row['path']).unlink()
    Path(original['path']).unlink()
    for row in plan['global_keep']:
        if not Path(row['path']).is_file() or Path(row['path']).stat().st_size!=row['bytes']:raise ValueError('Keeper missing after pruning')
    if any(Path(row['path']).exists() for row in plan['global_remove']) or Path(original['path']).exists():raise ValueError('Removal not confirmed')
    receipt=dict(status='COMPLETE',retained_checkpoints=16,pruned_checkpoints=52,retained_bytes=sum(v['bytes'] for v in plan['global_keep']),weight_bytes_removed=sum(v['bytes'] for v in plan['global_remove']),duplicate_archive_bytes_removed=original['bytes'],metadata_archive_sha256=sha(target),retained_hashes_verified=True,historical_manifests_unchanged=True,time=time.time())
    (DEST/'PRUNING_RECEIPT.json').write_text(json.dumps(receipt,indent=2)+'\n')
    notice=dict(status='INTENTIONAL_RETENTION_V1',manifest=str(DEST/'PLAN.json'),verification=str(DEST/'PRUNING_RECEIPT.json'),remaining=16,intentionally_removed=52,old_weight_references_are_historical=True)
    (scope/'recovery_final_v1/RETENTION_NOTICE_v1.json').write_text(json.dumps(notice,indent=2)+'\n')
    save('RESULT.json',receipt);save('STATUS.json',receipt)
if __name__=='__main__':
    try:main()
    except BaseException as e:save('STATUS.json',dict(status='FAILED',error=type(e).__name__+': '+str(e),time=time.time()));raise
