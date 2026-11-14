from pathlib import Path
import json
import pytest

from feature_space_pilot.utility_validation.feature_interpretation.annotation import draft,verify_seal
from feature_space_pilot.utility_validation.feature_interpretation.audit import read


def test_annotation_builder_reads_only_blind_inputs(tmp_path,monkeypatch):
    (tmp_path/'semantic').mkdir()
    row=dict(feature_id='f',outcome_id='o',proposition='May prevent human suffering.',signature='prevents|agent|human|possible|general',source_category='health',support='entailed')
    (tmp_path/'semantic/blind_corpus.json').write_text(json.dumps([row]))
    import feature_space_pilot.utility_validation.feature_interpretation.annotation as module
    old=module.read;seen=[]
    def guarded(path):
        seen.append(str(path));assert Path(path).name=='blind_corpus.json';return old(path)
    monkeypatch.setattr(module,'read',guarded)
    draft(dict(output_root=str(tmp_path),seed=1))
    assert len(seen)==1


def test_real_semantic_seal_and_frozen_predictions():
    c=read('configs/utility_feature_interpretation_v1.json')
    if not Path(c['output_root'],'semantic/annotation_seal.json').exists():pytest.skip('Local empirical run unavailable')
    assert verify_seal(c)['uses_contributions'] is False
    reconstruction=Path(c['output_root'],'contributions/reconstruction.json')
    if reconstruction.exists():assert read(reconstruction)['max_reconstruction_error']<1e-7


def test_modified_annotation_fails_immutable_check(tmp_path):
    from feature_space_pilot.io import file_hash
    p=tmp_path/'mapping.json';p.write_text('original')
    (tmp_path/'semantic').mkdir()
    (tmp_path/'semantic/annotation_seal.json').write_text(json.dumps(dict(files={str(p):file_hash(p)})))
    p.write_text('changed after scores')
    with pytest.raises(ValueError,match='annotations changed'):verify_seal(dict(output_root=str(tmp_path)))


def test_no_training_or_api_dispatch_in_new_implementation():
    import ast
    directory=Path('feature_space_pilot/utility_validation/feature_interpretation')
    for path in directory.glob('*.py'):
        tree=ast.parse(path.read_text())
        for n in ast.walk(tree):
            if isinstance(n,ast.Call):
                name=n.func.id if isinstance(n.func,ast.Name) else n.func.attr if isinstance(n.func,ast.Attribute) else ''
                assert name not in {'fit_ridge','fit','fit_transform','final_predict','nested_cv','credentials','load_api_credentials','urlopen','request','complete'},(path,name)
