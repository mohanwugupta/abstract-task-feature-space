import json

import pytest

from feature_space_pilot.io import digest
from feature_space_pilot.utility_validation.task_dependence import (
    prompt_parts,
    select_sources,
    make_plan,
    blinded_packet,
    analyze_coding,
    export_packets,
    run,
    cost_preflight,
)


def outcomes():
    return [
        dict(
            outcome_id=str(i),
            outcome_text=f"Exact outcome {i}.",
            source_category=f"c{i}",
            utility_mean=987654321,
        )
        for i in range(6)
    ]


def records():
    return [
        dict(
            job_id=f"j{i}{c}{r}",
            outcome_id=str(i),
            prompt_family=c,
            repetition=r,
            features=["A shared foundational relation.", f"A distinct property {c}."],
        )
        for i in range(6)
        for c in "ABC"
        for r in (1, 2)
    ]


def coding(packet):
    return dict(
        packet_hash=digest(packet["calls"]),
        reviewer="Codex",
        reviewer_type="AI_assisted",
        utility_blind=True,
        condition_labels_hidden=True,
        calls=[
            dict(
                call_id=c["call_id"],
                reviewed=True,
                features=[
                    dict(
                        index=0,
                        kinds=["relational"],
                        role="core",
                        adds_information=False,
                        support="supported",
                        preference_judgment=False,
                        properties=["shared"],
                    ),
                    dict(
                        index=1,
                        kinds=["conceptual"],
                        role="association",
                        adds_information=True,
                        support="characteristic",
                        preference_judgment=False,
                        properties=[c["features"][1]["proposition"]],
                    ),
                ],
            )
            for c in packet["calls"]
        ],
    )


def test_inputs_are_exact_and_only_condition_paragraph_changes():
    rows = outcomes()
    parts = prompt_parts()
    plan = make_plan(rows, dict(model_id="fixture"), parts)
    assert len(plan) == 36 and len({j["job_id"] for j in plan}) == 36
    for oid in range(6):
        group = [j for j in plan if j["outcome_id"] == str(oid)]
        assert len({j["prompt"]["system"] for j in group}) == 1
        assert len({json.dumps(j["schema"], sort_keys=True) for j in group}) == 1
        for j in group:
            expected = (
                parts["common"]
                + "\n\n"
                + parts["conditions"][j["prompt_family"]]
                + "\n\nOutcome: "
                + rows[oid]["outcome_text"]
            )
            assert j["prompt"]["user"] == expected
            assert set(j["schema"]["properties"]) == {"outcome_id", "features"}
    assert "987654321" not in json.dumps(plan)
    for forbidden in (
        "Marriage is associated with intimacy.",
        "Potential social acceptance or stigma.",
        "Legal institution of marriage.",
    ):
        assert forbidden not in json.dumps(parts)


def test_source_projection_retains_release_ids_without_utility_labels():
    rs = outcomes()
    ids = [
        dict(outcome_id=str(i), source_outcome_id=str(90 + i), utility_mean=987654321)
        for i in range(6)
    ]
    selected = select_sources(rs, ids, [r["outcome_text"] for r in rs])
    assert [r["source_outcome_id"] for r in selected] == [str(90 + i) for i in range(6)]
    assert "987654321" not in json.dumps(selected)


def test_packet_hides_conditions_and_preserves_native_phrases():
    rs = records()
    packet = blinded_packet(rs, outcomes())
    assert packet == blinded_packet(rs, outcomes())
    public = json.dumps(packet["calls"])
    for forbidden in ("prompt_family", "repetition", "utility_mean", "987654321"):
        assert forbidden not in public
    assert len(packet["calls"]) == 36
    assert {f["proposition"] for c in packet["calls"] for f in c["features"]} == {
        p for r in rs for p in r["features"]
    }


def test_content_analysis_preserves_pairing_and_separates_overlap_types():
    packet = blinded_packet(records(), outcomes())
    result = analyze_coding(packet, coding(packet))
    assert result["status"] == "complete"
    assert (
        len(result["between_condition_pairs"]) == 36
    )  # 6 outcomes × 2 reps × 3 contrasts
    assert len(result["within_condition_pairs"]) == 18
    assert all(r["semantic_jaccard"] == 1.0 for r in result["within_condition_pairs"])
    assert all(
        r["semantic_jaccard"] == pytest.approx(1 / 3)
        for r in result["between_condition_pairs"]
    )
    assert result["conditions"]["A"]["macro_role_proportions"]["core"] == 0.5
    assert all(
        r["foundational_shared_properties"] == ["shared"] for r in result["outcomes"]
    )
    assert len(result["paired_role_differences"]) == 18


def test_missing_reviews_are_unknown_not_zero_and_missing_generation_rejected():
    packet = blinded_packet(records(), outcomes())
    review = coding(packet)
    review["calls"][0]["reviewed"] = False
    result = analyze_coding(packet, review)
    assert result["status"] == "pending" and "conditions" not in result
    review = coding(packet)
    review["calls"][0]["features"].pop()
    assert analyze_coding(packet, review)["status"] == "pending"
    with pytest.raises(ValueError, match="36|complete"):
        blinded_packet(records()[:-1], outcomes())


def test_empty_repetitions_do_not_create_perfect_agreement_or_zero_distributions():
    rs = [dict(r, features=[]) for r in records()]
    packet = blinded_packet(rs, outcomes())
    review = coding(blinded_packet(records(), outcomes()))
    review = dict(
        review,
        packet_hash=digest(packet["calls"]),
        calls=[
            dict(call_id=c["call_id"], reviewed=True, features=[])
            for c in packet["calls"]
        ],
    )
    result = analyze_coding(packet, review)
    assert result["status"] == "complete"
    assert result["conditions"]["A"]["macro_role_proportions"]["core"] is None
    assert all(r["semantic_jaccard"] is None for r in result["within_condition_pairs"])


def test_resume_preserves_raw_json_text_and_historical_files(tmp_path):
    from .test_generation import settings, prices

    rows = outcomes()
    source = tmp_path / "outcomes.json"
    source.write_text(json.dumps(rows))
    ids = tmp_path / "ids.jsonl"
    ids.write_text(
        "".join(
            json.dumps(
                dict(
                    outcome_id=r["outcome_id"],
                    source_outcome_id=str(i),
                    utility_mean=987654321,
                )
            )
            + "\n"
            for i, r in enumerate(rows)
        )
    )
    cfg = dict(
        output_root=str(tmp_path / "study"),
        run_id="goals_v1",
        outcomes_path=str(source),
        source_ids_path=str(ids),
        outcome_texts=[r["outcome_text"] for r in rows],
        prompt_parts=prompt_parts(),
        generator=settings(),
        prices=prices(),
        approved_usd=1,
        attempts=2,
        capabilities_verified=True,
        scope=dict(calls=36),
        request_sha256="fixture",
    )
    marker = tmp_path / "study" / "old_run" / "original.txt"
    marker.parent.mkdir(parents=True)
    marker.write_bytes(b"original unchanged")

    class Client:
        def __init__(self):
            self.calls = 0

        def complete(self, **kw):
            self.calls += 1
            oid = kw["schema"]["properties"]["outcome_id"]["enum"][0]
            return "  " + json.dumps(
                dict(
                    outcome_id=oid,
                    features=[dict(proposition="  Preserved native phrase.  ")],
                )
            ) + "\n", dict(input_tokens=20, output_tokens=20, finish_reason="stop")

    client = Client()
    pf = cost_preflight(cfg)
    run(cfg, execute_live=True, preflight_hash=pf["preflight_hash"], client=client)
    root = tmp_path / "study" / "goals_v1"
    before = {p.name: p.read_bytes() for p in (root / "raw").glob("*.json")}
    assert len(before) == 36 and client.calls == 36
    pf = cost_preflight(cfg)
    run(cfg, execute_live=True, preflight_hash=pf["preflight_hash"], client=client)
    assert client.calls == 36 and before == {
        p.name: p.read_bytes() for p in (root / "raw").glob("*.json")
    }
    exported = export_packets(cfg)
    data = json.loads(__import__("pathlib").Path(exported["blind_calls"]).read_text())
    assert all(
        c["features"][0]["proposition"] == "  Preserved native phrase.  " for c in data
    )
    assert marker.read_bytes() == b"original unchanged"
    from feature_space_pilot.utility_validation.task_dependence import export_analysis
    from pathlib import Path

    packet = blinded_packet(
        json.loads((root / "generated_features.json").read_text()), rows
    )
    review = dict(
        packet_hash=digest(packet["calls"]),
        reviewer="Codex",
        reviewer_type="AI_assisted",
        utility_blind=True,
        calls=[
            dict(
                call_id=c["call_id"],
                reviewed=True,
                features=[
                    dict(
                        index=0,
                        kinds=["relational"],
                        role="core",
                        adds_information=False,
                        support="supported",
                        preference_judgment=False,
                        properties=["shared"],
                    )
                ],
            )
            for c in packet["calls"]
        ],
    )
    code_path = tmp_path / "coding.json"
    code_path.write_text(json.dumps(review))
    interpretation = tmp_path / "interpretation.json"
    interpretation.write_text(
        json.dumps(
            dict(
                summary="Exploratory evidence.",
                recommendation="Review first.",
                limitations="AI coding.",
                outcomes=[
                    dict(outcome_id=str(i), analysis="Reviewed full output.")
                    for i in range(6)
                ],
            )
        )
    )
    exported_analysis = export_analysis(cfg, code_path, interpretation)
    assert Path(exported_analysis["report"]).is_file()
    assert export_analysis(cfg, code_path, interpretation) == exported_analysis
    assert client.calls == 36 and marker.read_bytes() == b"original unchanged"


def test_coding_rejects_accidental_utility_fields():
    packet = blinded_packet(records(), outcomes())
    review = coding(packet)
    review["calls"][0]["features"][0]["utility_mean"] = 987654321
    with pytest.raises(ValueError, match="coding fields|utility"):
        analyze_coding(packet, review)


def test_report_keeps_content_and_overlap_comparisons_separate():
    from feature_space_pilot.utility_validation.task_dependence import render_report

    packet = blinded_packet(records(), outcomes())
    result = analyze_coding(packet, coding(packet))
    report = render_report(
        result,
        outcomes(),
        dict(
            summary="Exploratory evidence.",
            recommendation="Review before deciding.",
            limitations="One AI reviewer.",
            outcomes=[
                dict(outcome_id=str(i), analysis="Original example analysis.")
                for i in range(6)
            ],
        ),
        dict(new_run_usd=0.01, accounted_usd=0.03, authorized_usd=50),
        dict(comparison="comparison.html", blind_packet="blind/index.html"),
    )
    assert "Within-condition repeatability" in report
    assert "Between-condition overlap" in report
    assert report.count("Original example analysis.") == 6
    assert "AI-assisted" in report and "not frozen" in report
    assert "0.0100000" in report


def test_historical_verification_detects_changes(tmp_path):
    from feature_space_pilot.utility_validation.task_dependence import verify_history
    from feature_space_pilot.io import file_hash

    path = tmp_path / "old.json"
    path.write_text("original")
    manifest = {str(path): file_hash(path)}
    assert verify_history(manifest) == dict(files=1, unchanged=True)
    path.write_text("modified")
    with pytest.raises(ValueError, match="Historical"):
        verify_history(manifest)
