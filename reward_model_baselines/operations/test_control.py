import pytest
from .control import owned,shutdown

class FakeAPI:
    def __init__(self):self.pods=[dict(id='ours',name='unique-run',status='RUNNING'),dict(id='other',name='someone-else',status='RUNNING')];self.deleted=[]
    def call(self,method,path):
        if method=='GET':return dict(pods=self.pods)
        ident=path.split('/')[-1];self.deleted.append(ident);self.pods=[p for p in self.pods if p['id']!=ident];return {}

def test_shutdown_only_owns_exact_name_and_id():
    api=FakeAPI();assert shutdown(api,dict(name='unique-run',pod_id='ours'))
    assert api.deleted==['ours'] and api.pods[0]['id']=='other'

def test_mismatched_id_never_deletes_another_pod():
    api=FakeAPI();assert shutdown(api,dict(name='unique-run',pod_id='wrong'))
    assert api.deleted==[]

def test_orphan_creation_is_found_by_exact_unique_name():
    api=FakeAPI();assert shutdown(api,dict(name='unique-run',pod_id=None))
    assert api.deleted==['ours']

def test_budget_window_cannot_exceed_twenty_dollars():
    from .control import validate_plan
    cfg=dict(total_budget=20,compute_hours=2,max_gpu_rate=.5,non_compute_liability=4,deadline_epoch=1000,start_epoch=0)
    validate_plan(cfg)
    with pytest.raises(ValueError):validate_plan(dict(cfg,max_gpu_rate=10))
    with pytest.raises(ValueError):validate_plan(dict(cfg,max_gpu_rate=float('nan')))

def test_remote_python_arguments_respect_rest_schema_limit():
    from .control import API
    api=object.__new__(API);captured=[]
    api.call=lambda method,path,data:captured.append(data) or {}
    code='print(1)\n'*1000
    api.execute('our-pod',['python3','-c',code])
    argv=captured[0]['command'];assert all(len(s)<=4096 for s in argv)
    assert ''.join(argv[3:])==code

def test_worker_disables_unpinned_image_transfer_accelerator():
    from pathlib import Path
    for name in ['remote_pilot.py','bootstrap.py']:
        source=(Path(__file__).parent/name).read_text()
        assert "HF_HUB_ENABLE_HF_TRANSFER='0'" in source
