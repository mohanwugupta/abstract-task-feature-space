import json
from pathlib import Path
import pytest
from .control import budget,owned
from .backup import sync_sealed,sha

def test_cumulative_budget_and_under_24h():
    c=dict(total_cap=20,prior_reserve=.5,compute_cap=8.5,noncompute=11,hours=23.5,max_rate=.35)
    budget(c)
    for patch in [dict(prior_reserve=1),dict(hours=24),dict(max_rate=.5),dict(total_cap=21),dict(hours=float('nan'))]:
        with pytest.raises(ValueError):budget(dict(c,**patch))
    assert not owned(dict(name='other',id='other'),dict(name='ours',pod_id='ours'))

def test_only_sealed_epochs_backup_and_preserve_mismatch(tmp_path):
    run=tmp_path/'run';dest=tmp_path/'global';e=run/'selection/fit/epoch_1';e.mkdir(parents=True)
    (e/'weights.safetensors').write_bytes(b'checkpoint');(run/'scratch_resume.pt').write_bytes(b'optimizer')
    assert sync_sealed(run,dest,{})=={}
    (e/'EPOCH_SEAL.json').write_text(json.dumps(dict(files={'weights.safetensors':sha(e/'weights.safetensors')})))
    index=sync_sealed(run,dest,{})
    assert len(index)==2 and not (dest/'scratch_resume.pt').exists()
    assert sync_sealed(run,dest,index)==index
    (dest/'selection/fit/epoch_1/weights.safetensors').write_bytes(b'changed')
    with pytest.raises(ValueError):sync_sealed(run,dest,{})

def test_final_inventory_includes_metadata_excludes_mutable(tmp_path):
    run=tmp_path/'run';run.mkdir();(run/'FROZEN.json').write_text('{}');(run/'scratch_resume.json').write_text('{}')
    index=sync_sealed(run,tmp_path/'global',{},final=True)
    assert set(index)=={'FROZEN.json'}
