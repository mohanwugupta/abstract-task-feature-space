import pytest
from feature_space_pilot.io import file_hash
from feature_space_pilot.utility_validation.storage import freeze
from feature_space_pilot.utility_validation.method_appendix.report import score


def test_sealed_single_shot_with_existing_released_value_schema(tmp_path):
    root=tmp_path/'run'; source=tmp_path/'paper'; ids=[f'v{i:03}' for i in range(120)]
    freeze(source/'utilities.json',[dict(model_id='gpt-4o',outcome_id=i,utility_mean=float(j)) for j,i in enumerate(ids)])
    freeze(source/'pairwise.json',[])
    freeze(tmp_path/'source_config.json',dict(reconstruction_root=str(source)))
    freeze(root/'audit/split.json',dict(validation=ids))
    freeze(root/'audit/registration.json',dict(target_file_hash=file_hash(source/'utilities.json')))
    method=dict(candidate='B0',secondary=['text','baseline_prose_pca','training_mean'],files={})
    freeze(root/'audit/method_freeze.json',method)
    rows=[]
    for name,offset in [('B0',.1),('text',2.),('baseline_prose_pca',3.),('training_mean',4.)]:
        rows += [dict(embedding='mpnet',method=name,outcome_id=i,source_category=str(j//20),prediction=j+offset) for j,i in enumerate(ids)]
    path=root/'validation/sealed_predictions.json'; freeze(path,rows)
    freeze(root/'audit/prediction_seal.json',dict(files={str(path):file_hash(path)},method_freeze_hash=file_hash(root/'audit/method_freeze.json')))
    config=dict(output_root=str(root),source_config=str(tmp_path/'source_config.json'),split_seed=1,bootstrap_repetitions=10)
    result=score(config)
    assert result['n_validation']==120 and result['baseline_fallback']
    assert result['primary_contrast'] is None
    assert result['secondary'][0]['estimate']==pytest.approx(-1.9)
    with pytest.raises(ValueError,match='already exists'): score(config)
