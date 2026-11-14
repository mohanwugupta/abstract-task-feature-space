import pytest
from utility_luna_transfer import quality


def test_quality_gate_no_utilities_or_opposite_merges():
    rows=[dict(id=1,outcome_id='x',run=1,feature_idx=0,verbatim_feature='prevents harm',status='native'),dict(id=1,outcome_id='x',run=1,feature_idx=1,verbatim_feature='causes harm',status='native')]
    result=quality.structural_sample(rows,{1:'An intervention prevents harm.'},[1])
    assert len(result['features'])==2
    assert result['features'][0]['verbatim_feature']!=result['features'][1]['verbatim_feature']
    assert 'utility' not in result['features'][0]
    with pytest.raises(ValueError):quality.structural_sample(rows,{1:'text'},[1,2])
