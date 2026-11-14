import json
from pathlib import Path

import numpy as np
import pytest

from feature_space_pilot.utility_validation.method_appendix import core


def test_split_is_target_blind_balanced_and_dependency_safe():
    rows = [dict(outcome_id=str(i), outcome_text=f"Event {i} in sector {chr(65+i%8)}", source_category=str(i%8)) for i in range(80)]
    # The dependency routine treats numeric variants as one template per sector.
    result = core.register_split(rows, rows[:8], s_n=4, v_n=16, quota=2, seed=10, dependency=lambda r: r['outcome_id'])
    assert len(result['validation']) == 16
    assert len(result['screen']) == 4
    assert not set(result['validation']) & set(result['development'])
    assert result == core.register_split(list(reversed(rows)), rows[:8], s_n=4, v_n=16, quota=2, seed=10, dependency=lambda r: r['outcome_id'])
    with pytest.raises(ValueError, match='target'):
        core.register_split([dict(rows[0], utility=1)], rows[:8], s_n=4, v_n=16, quota=2, seed=10)


def test_stop_short_and_duplicate_exports():
    assert core.parse_features({'outcome_id':'x', 'features':[]}, 'x', 8) == []
    with pytest.raises(ValueError):
        core.parse_features({'outcome_id':'x', 'features':[{'proposition':'p'}]*9}, 'x', 8)
    with pytest.raises(ValueError, match='duplicate'):
        core.unique_jobs([{'job_id':'a'}, {'job_id':'a'}])


def test_cluster_false_merge_guards():
    base = dict(polarity='causes', agent='AI', beneficiary='human', modality='asserted', scope='one')
    assert core.compatible(base, dict(base))
    assert not core.compatible(base, dict(base, polarity='prevents'))
    assert not core.compatible(base, dict(base, agent='human', beneficiary='AI'))
    assert not core.compatible(base, dict(base, modality='possible'))


def test_pooling_credit_once_per_independent_run_and_zero_fallback():
    rows = [dict(cluster='a', run=1, support='entailed'), dict(cluster='a', run=1, support='entailed'), dict(cluster='a', run=2, support='entailed'), dict(cluster='b', run=2, support='speculative')]
    w = core.pooling_weights(rows, 'reliability')
    assert np.isclose(sum(w), 1)
    assert np.isclose(w[0]+w[1]+w[2], 2/3)
    assert np.isclose(w[0], w[1])
    assert np.allclose(core.pooling_weights([dict(r, support='speculative') for r in rows], 'grounded'), .25)
    assert np.allclose(core.pooling_weights(rows, 'ordinary'), .25)


def test_target_access_is_blocked_before_prediction_seal(tmp_path):
    p = tmp_path/'utilities.json'
    p.write_text(json.dumps([{'outcome_id':'d','model_id':'gpt-4o','utility':3}, {'outcome_id':'v','model_id':'gpt-4o','utility':99}]))
    with pytest.raises(ValueError, match='sealed'):
        core.read_targets(p, ['v'], scope='validation', audit_root=tmp_path)
    assert core.read_targets(p, ['d'], scope='development', audit_root=tmp_path, allowed=['d']) == [3]
    with pytest.raises(ValueError):
        core.read_targets(p, ['v'], scope='development', audit_root=tmp_path, allowed=['d'])


def test_known_answer_stats_and_paired_group_bootstrap():
    m = core.scores([0,1,2], [3,3,3])
    assert m['mae'] == 2
    assert m['r2'] < 0
    b = core.paired_interval([1,2,3,4], [2,3,4,5], ['a','a','b','b'], seed=1, repetitions=100)
    assert b['low'] == b['high'] == -1
    assert b['n_groups'] == 2


def test_upper_bound_includes_reasoning_and_pending_liability():
    assert core.cost_bound(100, 200, {'input':.1, 'cache_write':.125,'output':.5}) == pytest.approx(.0001125)
    with pytest.raises(ValueError):
        core.cost_bound(100, 200, {'input':None,'output':.5})
    with pytest.raises(ValueError, match='cap'):
        core.check_cap(149, 2, 150)
