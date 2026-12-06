import json,os
from pathlib import Path
from datetime import datetime,timezone,timedelta
import pytest
from luna_pairwise_cross_encoder.core import require_authorization,freeze,sha
from luna_pairwise_cross_encoder.durability import verify_independent_copy
from luna_pairwise_cross_encoder.data_contract import training_access


def test_new_scoped_budget_and_absolute_window_required(tmp_path,monkeypatch):
    with pytest.raises(ValueError):require_authorization(None,'smoke')
    now=datetime.now(timezone.utc);a=dict(authorized=True,stages=['smoke'],pod_id='ours',independent_shutdown_verified=True,checkpoint_approved=True,max_compute_hours=2,gpu_rate_usd_hour=1,compute_cap_usd=2,non_compute_allowance_usd=1,total_cap_usd=3,started_utc=(now-timedelta(seconds=10)).isoformat(),deadline_utc=(now+timedelta(seconds=7100)).isoformat())
    p=tmp_path/'approval.json';monkeypatch.setenv('RUNPOD_POD_ID','ours');p.write_text(json.dumps(a));require_authorization(p,'smoke')
    with pytest.raises(ValueError):require_authorization(p,'select')
    for change in [dict(total_cap_usd=1),dict(deadline_utc=(now+timedelta(hours=3)).isoformat()),dict(gpu_rate_usd_hour=float('nan')),dict(pod_id='other')]:
        p.write_text(json.dumps(dict(a,**change)))
        with pytest.raises(ValueError):require_authorization(p,'smoke')


def test_original_target_paths_and_nontraining_imports_denied(tmp_path):
    data=tmp_path/'prepared';raw=tmp_path/'original.csv';raw.write_text('secret-label-fixture')
    freeze(data/'audit/input_manifest.json',dict(original_sources={str(raw):sha(raw)}))
    freeze(data/'identity/reserved_pairs.json',dict(rows=[]))
    with training_access(data):
        with pytest.raises(PermissionError):raw.read_text()
        with pytest.raises(PermissionError):(data/'identity/reserved_pairs.json').read_text()


def test_independent_backup_requires_real_readback_and_external_controller(tmp_path,monkeypatch):
    monkeypatch.delenv('RUNPOD_POD_ID',raising=False)
    backup=tmp_path/'backup';p=backup/'weights.safetensors';p.parent.mkdir();p.write_bytes(b'synthetic checkpoint')
    manifest=tmp_path/'manifest.json';freeze(manifest,dict(files={'weights.safetensors':dict(sha256=sha(p),bytes=p.stat().st_size)},bytes=p.stat().st_size,checkpoint_files=1))
    assert verify_independent_copy(manifest,backup,tmp_path/'verified.json')['readback_verified']
    p.write_bytes(b'wrong')
    with pytest.raises(ValueError):verify_independent_copy(manifest,backup,tmp_path/'no.json')
    monkeypatch.setenv('RUNPOD_POD_ID','ours')
    with pytest.raises(ValueError):verify_independent_copy(manifest,backup,tmp_path/'no.json')
