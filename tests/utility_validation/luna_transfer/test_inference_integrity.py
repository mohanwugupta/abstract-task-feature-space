import pytest
from utility_luna_transfer import inference
from utility_luna_transfer.inputs import sha,freeze


def test_loaded_bundle_rejects_tampered_readout_before_encoding(tmp_path,monkeypatch):
    model=tmp_path/'models/source_augmented_baseline_mean.json'
    freeze(model,{'mode':'text','ridge':{}})
    freeze(tmp_path/'FINAL_MODEL_SEAL.json',{'files':{str(model):sha(model)}})
    model.write_text('{"mode":"text","ridge":{"intercept":999}}')
    monkeypatch.setattr(inference,'encode_local',lambda *a:pytest.fail('Tampered model must fail before encoding'))
    row=dict(description='A person swims.',generations=[dict(outcome_id='x',features=[])]*2)
    with pytest.raises(ValueError,match='hash|seal'):
        inference.predict_outcomes([row],tmp_path)
