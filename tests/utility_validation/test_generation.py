import json
from pathlib import Path

import pytest

from feature_space_pilot.utility_validation.generation import (
    jobs,
    preflight,
    execute,
    completed,
)
from feature_space_pilot.utility_validation.storage import freeze


def settings():
    return dict(
        model_id="gpt-4o",
        provider="openai_compatible",
        base_url="https://api.openai.com/v1",
        api_key_env="UNUSED",
        max_output_tokens=300,
        max_input_tokens=5000,
        supports_structured_outputs=True,
        supports_temperature=False,
        supports_seed=False,
        token_counting=dict(
            method="tiktoken_payload_plus_margin_v1", framing_margin_tokens=256
        ),
    )


def prices():
    return dict(
        model_id="gpt-4o",
        revision="test",
        input_per_million=2.0,
        output_per_million=8.0,
        verified_at="test fixture",
        source_url="fixture",
    )


class Client:
    def __init__(self):
        self.calls = 0

    def complete(self, **kwargs):
        self.calls += 1
        oid = kwargs["schema"]["properties"]["outcome_id"]["enum"][0]
        return json.dumps(
            dict(outcome_id=oid, features=[dict(proposition="Transfers resources.")])
        ), dict(
            input_tokens=200,
            output_tokens=20,
            finish_reason="stop",
            response_model="fixture",
        )


def test_exact_call_counts_and_no_utility_input():
    rows = [
        dict(outcome_id=str(i), outcome_text=f"Outcome {i}", utility_mean=99999)
        for i in range(60)
    ]
    assert len(jobs(rows[:12], settings())) == 72
    assert len(jobs(rows, settings())) == 360
    assert "99999" not in json.dumps(jobs(rows, settings()))
    revision = dict(
        round=1,
        reviewer="human",
        utility_blind=True,
        reason="Blind audit failure",
        templates={"P1": "List up to eight grounded properties.\n{outcome_text}"},
    )
    old = {j["job_id"] for j in jobs(rows[:1], settings())}
    revised = {j["job_id"] for j in jobs(rows[:1], settings(), revision=revision)}
    assert len(old & revised) == 4


def test_zero_budget_prevents_any_call_and_resume_preserves_raw(tmp_path):
    js = jobs([dict(outcome_id="a", outcome_text="You receive $1.")], settings())
    c = Client()
    with pytest.raises(ValueError, match="budget"):
        execute(js, tmp_path, settings(), prices(), approved_usd=0, client=c)
    assert c.calls == 0
    cost = preflight(js, tmp_path, settings(), prices())["remaining_ceiling_usd"]
    with pytest.raises(ValueError, match="budget"):
        execute(js, tmp_path, settings(), prices(), approved_usd=cost / 2, client=c)
    assert c.calls == 0
    execute(js, tmp_path, settings(), prices(), approved_usd=1, client=c)
    assert c.calls == 6
    before = {p.name: p.read_bytes() for p in (tmp_path / "raw").glob("*.json")}
    execute(js, tmp_path, settings(), prices(), approved_usd=1, client=c)
    assert c.calls == 6 and len(completed(tmp_path)) == 6
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "raw").glob("*.json")}
    assert preflight(js, tmp_path, settings(), prices())["remaining_calls"] == 0
    with pytest.raises(ValueError, match="Immutable"):
        freeze(next((tmp_path / "raw").glob("*.json")), {})


def test_unknown_transport_liability_blocks_retry(tmp_path):
    js = jobs([dict(outcome_id="a", outcome_text="You rest.")], settings())

    class Broken:
        def complete(self, **kwargs):
            raise TimeoutError("fixture")

    with pytest.raises(TimeoutError):
        execute(js, tmp_path, settings(), prices(), approved_usd=1, client=Broken())
    c = Client()
    with pytest.raises(ValueError, match="Unresolved"):
        execute(js, tmp_path, settings(), prices(), approved_usd=1, client=c)
    assert c.calls == 0


def test_invalid_json_retries_once_and_counts_both_attempts(tmp_path):
    js = jobs([dict(outcome_id="a", outcome_text="You rest.")], settings())[:1]

    class OnceInvalid(Client):
        def complete(self, **kwargs):
            if self.calls == 0:
                self.calls += 1
                return "invalid", dict(
                    input_tokens=200, output_tokens=20, finish_reason="stop"
                )
            return super().complete(**kwargs)

    c = OnceInvalid()
    execute(js, tmp_path, settings(), prices(), approved_usd=1, client=c)
    assert c.calls == 2 and len(completed(tmp_path)) == 1
    assert len(list((tmp_path / "raw").glob("*.json"))) == 2
