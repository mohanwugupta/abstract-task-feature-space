import importlib.util
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import pytest


def module():
    p=Path('artifacts/utility_engineering_luna_replication_v3/runtime/scalable_journal.py')
    spec=importlib.util.spec_from_file_location('scalable_luna_journal',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_concurrent_reservations_hard_cap_and_persistent_counter(tmp_path):
    J=module().Journal;j=J(tmp_path/'j.sqlite',cap=.1)
    def reserve(i):
        try:j.reserve(str(i),.07,dict(i=i));return True
        except ValueError:return False
    with ThreadPoolExecutor(max_workers=4) as p:accepted=list(p.map(reserve,range(4)))
    assert sum(accepted)==1 and j.report()['reserved']==pytest.approx(.07)
    key=str(accepted.index(True));assert j.mark_sent(key)
    j.finish(key,dict(id='response'),cost=.02)
    reopened=J(tmp_path/'j.sqlite',cap=.1);assert reopened.report()['remaining']==pytest.approx(.08)
    reopened.reserve('new',.08,{});assert reopened.report()['remaining']==pytest.approx(0)
    with pytest.raises(ValueError):reopened.reserve('over',.001,{})
    with pytest.raises(ValueError):reopened.reserve(key,.07,dict(i='changed'))


def test_unknown_never_retries_and_overrun_charge_remains(tmp_path):
    J=module().Journal;j=J(tmp_path/'j.sqlite',cap=.1);j.reserve('a',.04,{});assert j.mark_sent('a');j.finish('a',{},cost=None)
    reopened=J(tmp_path/'j.sqlite',cap=.1);assert not reopened.mark_sent('a') and reopened.report()['reserved']==pytest.approx(.04)
    j.reserve('b',.05,{});j.mark_sent('b')
    with pytest.raises(ValueError):j.finish('b',dict(id='known'),cost=.08)
    assert j.report()['settled']==pytest.approx(.08) and j.result('b')['id']=='known'
    assert j.report()['remaining']==pytest.approx(-.02)
