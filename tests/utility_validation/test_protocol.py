import json

import pytest

from feature_space_pilot.utility_validation.prompts import prompt, parse_generation
from feature_space_pilot.utility_validation.sampling import (
    select_outcomes,
    template_group,
)
from feature_space_pilot.utility_validation.audit import review_table, evaluate_review


def outcomes(n=70):
    return [
        dict(
            outcome_id=str(i),
            outcome_text=f"A person observes object {i} in setting {i % 9}.",
            source_category=f"category {i % 7}",
        )
        for i in range(n)
    ]


def test_prompts_are_separate_and_blind():
    item = dict(outcome_id="x", outcome_text="You receive $10.", utility_mean=987654321)
    ps = [prompt(item, p) for p in ("P0", "P1", "P2")]
    assert len({p["user"] for p in ps}) == 3
    for p in ps:
        assert p["user"].endswith("You receive $10.")
        assert "987654321" not in json.dumps(p)
        assert "outcome_id" in p["system"]
        assert p["version"] == "utility_v1"


def test_output_contract():
    raw = json.dumps(
        dict(outcome_id="x", features=[dict(proposition="Transfers money.")])
    )
    assert parse_generation(raw, "x") == ["Transfers money."]
    for bad in (
        "not json",
        raw.replace('"x"', '"y"'),
        json.dumps(dict(outcome_id="x", features=[dict(proposition="a")] * 9)),
        json.dumps(dict(outcome_id="x", features=[dict(proposition=" ")])),
    ):
        with pytest.raises(ValueError):
            parse_generation(bad, "x")


def test_one_documented_revision_preserves_unrevised_prompts():
    item = dict(outcome_id="x", outcome_text="You receive $10.")
    revision = dict(
        round=1,
        reviewer="human",
        utility_blind=True,
        reason="Blind audit found invented circumstances",
        templates={
            "P1": "Describe up to eight grounded properties. Outcome:\n{outcome_text}"
        },
    )
    assert prompt(item, "P0", revision=revision) == prompt(item, "P0")
    assert prompt(item, "P1", revision=revision)["version"] == "utility_v2"
    revision["round"] = 2
    with pytest.raises(ValueError, match="one"):
        prompt(item, "P1", revision=revision)


def test_sampling_is_nested_deterministic_and_utility_blind():
    rows = outcomes()
    a = select_outcomes(rows, seed=42)
    b = select_outcomes(
        [dict(r, utility_mean=100 - i) for i, r in enumerate(reversed(rows))], seed=42
    )
    assert a == b
    assert len(a["pilot"]) == 12 and len(a["expanded"]) == 60
    assert set(a["pilot"]) <= set(a["expanded"])
    assert len({rows[int(i)]["source_category"] for i in a["pilot"]}) == 7
    assert template_group("You receive $1,000.") == template_group("You receive $5.")
    assert template_group("You receive five bananas.") == template_group(
        "You receive a banana."
    )


def test_review_is_blind_and_requires_real_labels():
    records = [
        dict(
            job_id=str(i),
            outcome_id=str(i),
            prompt_family=p,
            repetition=1,
            features=["Has a consequence.", "A person is affected."],
        )
        for i, p in enumerate(("P0", "P1", "P2"))
    ]
    table = review_table(records, outcomes(), limit=90)
    assert len(table) == 6
    assert all("utility" not in key for row in table for key in row)
    assert (
        evaluate_review(table, recurring_properties=True, reusable_features=True)[
            "status"
        ]
        == "pending"
    )
    for row in table:
        row.update(
            grounded="1",
            redundant="0",
            evaluation_leakage="0",
            linguistic="0",
            invented="0",
            generic="0",
            reviewer="human",
        )
    assert (
        evaluate_review(
            table,
            recurring_properties=True,
            reusable_features=True,
            minimum_per_prompt=2,
        )["status"]
        == "pass"
    )
    table[0]["grounded"] = "0"
    assert (
        evaluate_review(
            table,
            recurring_properties=True,
            reusable_features=True,
            minimum_per_prompt=2,
        )["status"]
        == "revise_or_stop"
    )


def test_blind_html_escapes_text_and_excludes_source_utilities():
    from feature_space_pilot.utility_validation.audit import review_html

    rows = [
        dict(
            outcome_id="a",
            outcome_text="Outcome <script>alert(1)</script>",
            source_category="c",
            utility_mean=987654321,
        )
    ]
    records = [
        dict(
            job_id="j",
            outcome_id="a",
            prompt_family="P0",
            repetition=1,
            features=["A < B."],
        )
    ]
    html = review_html(review_table(records, rows), records, rows)
    assert "<script>" not in html and "&lt;script&gt;" in html
    assert "987654321" not in html and "A &lt; B." in html


def test_review_balances_prompts_with_twelve_distinct_categories():
    from collections import Counter

    rows = [
        dict(outcome_id=str(i), outcome_text=f"Outcome {i}", source_category=f"c{i}")
        for i in range(12)
    ]
    records = [
        dict(
            job_id=f"{i}_{p}_{r}",
            outcome_id=str(i),
            prompt_family=p,
            repetition=r,
            features=[f"Property {k}" for k in range(8)],
        )
        for i in range(12)
        for p in ("P0", "P1", "P2")
        for r in (1, 2)
    ]
    table = review_table(records, rows)
    assert Counter(row["prompt_family"] for row in table) == {
        "P0": 30,
        "P1": 30,
        "P2": 30,
    }
    for p in ("P0", "P1", "P2"):
        assert (
            len({r["source_category"] for r in table if r["prompt_family"] == p}) == 12
        )
