from pathlib import Path
import pytest


def test_finalization_always_shuts_down_even_if_analysis_fails(tmp_path):
    from .finalize_v2 import guarded_shutdown
    events = []
    def failed():
        events.append('analysis')
        raise ValueError('synthetic analysis failure')
    def stop():
        events.append('shutdown')
        return True
    with pytest.raises(ValueError, match='synthetic'):
        guarded_shutdown(failed, stop)
    assert events == ['analysis', 'shutdown']


def test_successful_finalization_precedes_shutdown():
    from .finalize_v2 import guarded_shutdown
    events = []
    assert guarded_shutdown(lambda: events.append('persisted'), lambda: events.append('shutdown') or True)
    assert events == ['persisted', 'shutdown']


def test_bundle_includes_only_explicit_scientific_outputs(tmp_path):
    from .finalize_v2 import analysis_members
    for name in ['fit/x.json', 'evaluation/y.csv', 'report/z.md', '.env', 'weights/model.safetensors']:
        p = tmp_path/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('synthetic')
    assert sorted(str(p.relative_to(tmp_path)) for p in analysis_members(tmp_path)) == ['evaluation/y.csv', 'fit/x.json', 'report/z.md']
