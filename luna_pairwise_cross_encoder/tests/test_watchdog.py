import pytest
from luna_pairwise_cross_encoder.operations.watchdog import shutdown,API,validate

class Fake:
    def __init__(self):self.pods=[dict(id='ours',name='mohan-cross-smoke',status='RUNNING'),dict(id='other',name='another-lab-job',status='RUNNING')];self.deleted=[]
    def call(self,method,path):
        if method=='GET':return dict(pods=self.pods)
        self.deleted.append(path);self.pods=[p for p in self.pods if p['id']!=path.split('/')[-1]];return {}

def test_only_owned_pod_is_terminated():
    f=Fake();assert shutdown(f,dict(pod_id='ours',pod_name='mohan-cross-smoke'))
    assert f.deleted==['pods/ours'] and f.pods[0]['id']=='other'
    f=Fake();assert shutdown(f,dict(pod_id='ours',pod_name='wrong-name'));assert not f.deleted

def test_no_file_secret_fallback_and_no_implicit_budget(monkeypatch):
    monkeypatch.delenv('RUNPOD_API_KEY',raising=False)
    with pytest.raises(ValueError):API()
    with pytest.raises(ValueError):validate(dict(authorized=False))
