import json,shutil
import pytest
from luna_pairwise_cross_encoder.tests.test_pipeline import synthetic_evaluation_inputs
from luna_pairwise_cross_encoder.evaluate import evaluate
from luna_pairwise_cross_encoder.report import report

def test_real_selection_schema_and_preserved_partial_report(tmp_path):
    prepared=tmp_path/'prepared';run=tmp_path/'failed';synthetic_evaluation_inputs(prepared,run)
    p=run/'selection/source_only_selection.json';data=json.loads(p.read_text())
    for arch,v in data['chosen'].items():v['architecture']=arch
    p.write_text(json.dumps(data))
    evaluate(prepared,run)
    with pytest.raises(TypeError,match='multiple values'):report(prepared,run)
    assert len(list((run/'report').glob('*.png')))==3
    recovered=tmp_path/'recovered';shutil.copytree(run,recovered,ignore=lambda path,names:['report'] if path==str(run) else [])
    from .report_patch import corrected_function
    result=corrected_function()(prepared,recovered)
    assert result['figures']==3
    assert (recovered/'report/REPORT_SEAL.json').exists()
    assert 'independent' in (recovered/'report/RESULTS.md').read_text()
    assert not (run/'report/REPORT_SEAL.json').exists()
