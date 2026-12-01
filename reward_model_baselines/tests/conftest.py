"""All tests are offline and CPU-only, including the integration fixture."""
import socket
import pytest

@pytest.fixture(autouse=True)
def isolated_test_runtime(monkeypatch):
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES','')
    monkeypatch.setenv('HF_HUB_OFFLINE','1')
    monkeypatch.setenv('TRANSFORMERS_OFFLINE','1')
    monkeypatch.setenv('TOKENIZERS_PARALLELISM','false')
    def denied(*a,**kw):raise AssertionError('Network access forbidden in offline tests')
    monkeypatch.setattr(socket.socket,'connect',denied)
    monkeypatch.setattr(socket.socket,'connect_ex',denied)
    monkeypatch.setattr(socket,'create_connection',denied)
    monkeypatch.setattr(socket,'getaddrinfo',denied)
