"""Usefulness is measured on whole calls; version and prompt stay blinded."""

import json

import pytest

from feature_space_pilot.utility_validation.comparison import (
    make_packet,
    evaluate_comparison,
    comparison_html,
    export_comparison,
)


def fixture():
    outcomes = [
        dict(
            outcome_id=str(i),
            outcome_text=f"Possible outcome {i}.",
            source_category=f"category {i%2}",
            utility_mean=987654321,
        )
        for i in range(12)
    ]
    original = []
    revised = []
    for i in range(12):
        for p in ("P0", "P1", "P2"):
            for rep in (1, 2):
                base = dict(
                    outcome_id=str(i),
                    prompt_family=p,
                    repetition=rep,
                    generator="fixture",
                )
                original.append(
                    dict(
                        base,
                        job_id=f"old_{i}_{p}_{rep}",
                        features=["The described outcome happens."],
                    )
                )
                revised.append(
                    dict(
                        base,
                        job_id=f"new_{i}_{p}_{rep}",
                        features=[
                            "A person is affected.",
                            "A resource changes.",
                            "Two entities interact.",
                        ],
                    )
                )
    protocol = dict(
        rubric_version="useful_semantics_v2",
        minimum_mean_gain_per_call=1.0,
        minimum_improved_call_fraction=0.6,
        minimum_per_prompt_mean_gain=0.0,
        require_positive_grouped_ci_lower=True,
        minimum_grounding=0.8,
        maximum_evaluation_leakage=0.1,
        bootstrap_resamples=99,
        seed=42,
    )
    return original, revised, outcomes, protocol


def label(packet):
    features = [
        dict(
            row,
            grounded="1",
            redundant="0",
            restatement="0",
            informative_reusable="1",
            evaluation_leakage="0",
            linguistic="0",
            invented="0",
            generic="0",
            reviewer="human",
        )
        for row in packet["features"]
    ]
    for row in features:
        if packet["key"][row["call_id"]]["arm"] == "original":
            row.update(restatement="1", informative_reusable="0")
    calls = [dict(row, call_reviewed="1", reviewer="human") for row in packet["calls"]]
    decisions = dict(
        reviewer="human",
        reviewer_type="human",
        blinded=True,
        utility_blind=True,
        recurring_properties=True,
        reusable_features=True,
        examples=["Reviewed recurring properties across distinct outcomes."],
    )
    return features, calls, decisions


def test_packet_blinds_prompt_version_and_utilities_and_preserves_every_call():
    a, b, outcomes, protocol = fixture()
    packet = make_packet(a, b, outcomes, protocol)
    assert packet == make_packet(a, b, outcomes, protocol)
    assert len(packet["calls"]) == 144 and len(packet["features"]) == 288
    public = json.dumps(dict(calls=packet["calls"], features=packet["features"]))
    html = comparison_html(packet["calls"], packet["features"])
    for marker in (
        "987654321",
        "old_",
        "new_",
        "P0",
        "P1",
        "P2",
        "utility_mean",
        "prompt_family",
        "prompt_version",
    ):
        assert marker not in public and marker not in html
    assert "restatement" in public and "informative_reusable" in public


def test_grounded_restatements_have_zero_useful_yield_and_gain_is_per_call():
    packet = make_packet(*fixture())
    features, calls, decisions = label(packet)
    result = evaluate_comparison(packet, features, calls, decisions)
    assert result["status"] == "pass"
    assert result["paired"]["all"]["n_pairs"] == 72
    assert result["paired"]["all"]["mean_gain_per_call"] == 3.0
    assert result["paired"]["all"]["grouped_ci_95"] == [3.0, 3.0]
    assert result["summaries"]["original"]["P0"]["mean_useful_features_per_call"] == 0.0
    assert result["summaries"]["revised"]["P0"]["mean_useful_features_per_call"] == 3.0
    assert set(result["prompt_contrasts"]["revised"]) == {"P1-P0", "P2-P0"}


def test_unreviewed_calls_stay_unknown_and_empty_calls_stay_in_denominator():
    a, b, outcomes, protocol = fixture()
    b[0]["features"] = []
    packet = make_packet(a, b, outcomes, protocol)
    pending = evaluate_comparison(packet, packet["features"], packet["calls"])
    assert pending["status"] == "pending" and "paired" not in pending
    assert all(r["useful_features"] is None for r in pending["blind_call_status"])
    features, calls, decisions = label(packet)
    zero = next(r for r in calls if r["n_propositions"] == 0)
    zero["call_reviewed"] = ""
    assert (
        evaluate_comparison(packet, features, calls, decisions)["status"] == "pending"
    )
    zero["call_reviewed"] = "1"
    result = evaluate_comparison(packet, features, calls, decisions)
    assert result["paired"]["all"]["n_pairs"] == 72
    assert (
        next(r for r in result["per_call"] if r["call_id"] == zero["call_id"])[
            "useful_features"
        ]
        == 0
    )


def test_more_grounded_restatements_cannot_pass_the_revision_gate():
    packet = make_packet(*fixture())
    features, calls, decisions = label(packet)
    for row in features:
        row.update(restatement="1", informative_reusable="0")
    result = evaluate_comparison(packet, features, calls, decisions)
    assert (
        result["status"] == "stop"
        and result["paired"]["all"]["mean_gain_per_call"] == 0
    )
    assert not result["checks"]["mean_useful_gain"]
    assert "second revision" in result["recommendation"]


def test_review_requires_complete_frozen_provenance_and_human_blinding_attestation():
    packet = make_packet(*fixture())
    features, calls, decisions = label(packet)
    features[0]["proposition"] = "Changed original feature"
    with pytest.raises(ValueError, match="provenance"):
        evaluate_comparison(packet, features, calls, decisions)
    features, calls, decisions = label(packet)
    decisions["reviewer_type"] = "AI"
    assert (
        evaluate_comparison(packet, features, calls, decisions)["status"] == "pending"
    )
    with pytest.raises(ValueError, match="paired"):
        a, b, outcomes, protocol = fixture()
        make_packet(a, b[:-1], outcomes, protocol)
    with pytest.raises(ValueError, match="paired"):
        a, b, outcomes, protocol = fixture()
        make_packet(a[:-1], b[:-1], outcomes, protocol)


def test_exports_resume_immutably_and_freeze_gate_only_after_complete_review(tmp_path):
    args = fixture()
    initial = export_comparison(tmp_path, *args)
    assert initial["status"] == "pending" and initial["calls"] == 144
    assert not (tmp_path / "gate1.json").exists()
    from pathlib import Path

    path = Path(initial["comparison_snapshot"])
    before = {
        str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }
    assert initial == export_comparison(tmp_path, *args)
    assert before == {
        str(p.relative_to(path)): p.read_bytes() for p in path.rglob("*") if p.is_file()
    }
    packet = make_packet(*args)
    features, calls, decisions = label(packet)
    reviewed = export_comparison(
        tmp_path,
        *args,
        reviewed_features=features,
        reviewed_calls=calls,
        decisions=decisions,
    )
    assert reviewed["status"] == "pass"
    assert (
        json.loads((tmp_path / "gate1.json").read_text())["audit_protocol"]
        == "useful_semantics_v2"
    )
    assert (
        json.loads((tmp_path / "comparison_gate.json").read_text())["paired"]["all"][
            "n_pairs"
        ]
        == 72
    )


@pytest.mark.parametrize(
    "criterion,value",
    [
        ("grounded", "0"),
        ("redundant", "1"),
        ("restatement", "1"),
        ("informative_reusable", "0"),
        ("evaluation_leakage", "1"),
        ("linguistic", "1"),
        ("invented", "1"),
        ("generic", "1"),
    ],
)
def test_each_usefulness_requirement_is_independently_necessary(criterion, value):
    packet = make_packet(*fixture())
    features, calls, decisions = label(packet)
    target = next(
        r for r in features if packet["key"][r["call_id"]]["arm"] == "revised"
    )
    target[criterion] = value
    result = evaluate_comparison(packet, features, calls, decisions)
    assert (
        next(r for r in result["per_call"] if r["call_id"] == target["call_id"])[
            "useful_features"
        ]
        == 2
    )
