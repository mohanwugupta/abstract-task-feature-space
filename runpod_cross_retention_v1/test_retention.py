import hashlib
import pytest
from .retention import selected_keys,prune_local

def test_exact16_and_no_unselected_epochs():
    selection=dict(chosen={a:dict(architecture=a,epoch=1,learning_rate=1e-5) for a in ['independent','cross']})
    finals=dict(rows=[dict(architecture=a,seed=s,epoch=1,path=f'final/{a}_seed{s}') for a in selection['chosen'] for s in [20261202,20261203,20261204]])
    expected={f'selection/{a}_fold{f}_lr1e-05/epoch_1/weights.safetensors':{} for a in selection['chosen'] for f in range(5)}
    expected.update({v['path']+'/epoch_1/weights.safetensors':{} for v in finals['rows']})
    keep=selected_keys(selection,finals,expected)
    assert len(keep)==16
    with pytest.raises(ValueError):selected_keys(selection,dict(rows=finals['rows'][:-1]),expected)

def test_corrupt_keeper_prevents_any_deletion(tmp_path):
    run=tmp_path/'run';run.mkdir();keep=run/'keep.safetensors';other=run/'remove.safetensors';keep.write_bytes(b'CORRUPT!');other.write_bytes(b'keep until all guards pass')
    plan=dict(local_scope=str(tmp_path),canonical_local_run=str(run),keep_keys=['keep.safetensors'],delivery_manifest=dict(weights={'keep.safetensors':dict(sha256=hashlib.sha256(b'expected').hexdigest(),bytes=8)}),local_remove=[dict(path=str(other))],local_archives=[])
    with pytest.raises(ValueError):prune_local(plan)
    assert other.exists()
