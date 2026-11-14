import json
from pathlib import Path
from urllib.error import HTTPError

from feature_space_pilot.utility_validation.generation import execute, jobs
from .test_generation import settings, prices


def test_explicit_transient_error_reserves_unknown_cost_and_resumes_without_duplicates(
    tmp_path,
):
    settings_ = settings()
    prices_ = prices()
    plan = jobs([dict(outcome_id="o", outcome_text="An event.")], settings_)
    plan = plan[:1]

    class Client:
        def __init__(self):
            self.calls = 0

        def complete(self, **kw):
            self.calls += 1
            if self.calls == 1:
                raise HTTPError(
                    "https://example.test", 503, "Service Unavailable", None, None
                )
            return json.dumps(
                dict(outcome_id="o", features=[dict(proposition="An event occurs.")])
            ), dict(input_tokens=20, output_tokens=20, finish_reason="stop")

    client = Client()
    result = execute(
        plan,
        tmp_path / "run",
        settings_,
        prices_,
        approved_usd=1,
        client=client,
        retain_transport_failures=True,
    )
    assert (
        result["completed_calls"] == 1
        and result["budget"]["unsettled_reservations"] == 1
    )
    assert len(list((tmp_path / "run" / "transport_failures").glob("*.json"))) == 1
    assert client.calls == 2
    execute(
        plan,
        tmp_path / "run",
        settings_,
        prices_,
        approved_usd=1,
        client=client,
        retain_transport_failures=True,
    )
    assert client.calls == 2
