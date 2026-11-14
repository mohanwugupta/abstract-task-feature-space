import importlib.util
from pathlib import Path
from threading import Lock
import time
import pytest


def module():
    p=Path('artifacts/utility_engineering_luna_replication_v3/runtime/bounded_scheduler.py')
    spec=importlib.util.spec_from_file_location('luna_bounded_scheduler',p);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def test_completion_order_does_not_change_logical_samples():
    m=module();guard=Lock();active=0;maximum=0
    def work(i):
        nonlocal active,maximum
        with guard:active+=1;maximum=max(maximum,active)
        time.sleep(.002*(4-i%4))
        with guard:active-=1
        return i*i
    assert m.bounded_map(work,list(range(20)),3)==[i*i for i in range(20)]
    assert maximum<=3


def test_error_cannot_leave_bulk_queued_spending():
    m=module();started=[]
    def work(i):
        started.append(i)
        if i==0:raise RuntimeError('fixture failure')
        time.sleep(.02)
    with pytest.raises(RuntimeError):m.bounded_map(work,list(range(100)),3)
    assert len(started)<=3
