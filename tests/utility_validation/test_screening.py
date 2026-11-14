import json

import pytest

from feature_space_pilot.utility_validation.screening import (
    candidate_templates,
    make_plan,
    score_audit,
    select_prompts,
    freeze_method,
)


def outcomes():
    return [
        dict(
            outcome_id=str(i),
            outcome_text=f"Possible outcome {i}.",
            source_category=f"c{i}",
        )
        for i in range(12)
    ]


def settings():
    return dict(model_id="fixture", max_output_tokens=1200)


def test_exact_candidates_and_64_48_call_split():
    templates = candidate_templates()
    assert list(templates) == list("ABCDEFGH")
    assert "typical properties even when" in templates["B"]
    assert "pleasant, unpleasant, stressful, relieving" in templates["E"]
    rows = outcomes()
    first = make_plan(rows[:4], list("ABCDEFGH"), settings(), templates)
    second = make_plan(rows[4:], list("BDF"), settings(), templates)
    assert len(first) == 64 and len(second) == 48
    assert {r["outcome_id"] for r in first}.isdisjoint(r["outcome_id"] for r in second)
    assert {r["repetition"] for r in first} == {1, 2}
    assert all(
        "Only include properties actually supported" not in r["prompt"]["user"]
        for r in first
    )
    assert "987654321" not in json.dumps(
        make_plan([dict(rows[0], utility_mean=987654321)], ["A"], settings(), templates)
    )


def records():
    return [
        dict(
            job_id=f"j{i}{p}{r}",
            outcome_id=str(i),
            prompt_family=p,
            repetition=r,
            features=["May cause frustration.", "The event happens."],
        )
        for i in range(4)
        for p in "AB"
        for r in (1, 2)
    ]


def labels(rows):
    return dict(
        records_hash=__import__("feature_space_pilot.io", fromlist=["digest"]).digest(
            rows
        ),
        reviewer="Codex",
        reviewer_type="AI_qualitative",
        utility_blind=True,
        calls=[
            dict(
                job_id=r["job_id"],
                features=[
                    dict(
                        index=0,
                        support="characteristic",
                        valid=True,
                        adds_knowledge=True,
                        kinds=["affective", "causal"],
                        property="frustration",
                        duplicate=False,
                        preference_leakage=False,
                    ),
                    dict(
                        index=1,
                        support="entailed",
                        valid=True,
                        adds_knowledge=False,
                        kinds=["other"],
                        property="event_occurrence",
                        duplicate=False,
                        preference_leakage=False,
                    ),
                ],
            )
            for r in rows
        ],
    )


def test_characteristic_counts_as_valid_and_specific_features_need_not_recur():
    rs = records()
    audit = labels(rs)
    # One specific but valid characteristic stays eligible without recurrence.
    audit["calls"][0]["features"][0]["property"] = "unique_specific_property"
    result = score_audit(rs, audit)
    assert result["prompts"]["A"]["semantic_validity"] == 1.0
    assert result["prompts"]["A"]["non_paraphrase_per_call"] == 1.0
    assert result["prompts"]["A"]["support_counts"]["characteristic"] == 8
    assert result["prompts"]["A"]["richness_kinds_per_call"] == 3.0
    assert result["prompts"]["B"]["semantic_repeatability"] == 1.0
    assert result["prompts"]["B"]["exact_text_repeatability"] == 1.0
    assert any(row["n_outcomes"] == 1 for row in result["recurrence"])
    audit["calls"][0]["features"][0].update(support="speculative", valid=False)
    assert score_audit(rs, audit)["prompts"]["A"]["semantic_validity"] < 1.0


def test_selection_requires_only_round1_review_and_freeze_uses_complete_holdout(
    tmp_path,
):
    rs = records()
    audit = labels(rs)
    scores = score_audit(rs, audit)
    select_prompts(
        tmp_path,
        ["A", "B"],
        rs,
        audit,
        scores,
        dict(
            reviewer="Codex",
            reason="Qualitative screen",
            outcome_ids=["0", "1", "2", "3"],
        ),
    )
    assert json.loads((tmp_path / "selection.json").read_text())["selected"] == [
        "A",
        "B",
    ]
    with pytest.raises(ValueError, match="screen"):
        select_prompts(
            tmp_path,
            ["A"],
            rs,
            audit,
            scores,
            dict(reviewer="Codex", reason="Bad", outcome_ids=["11"]),
        )
    with pytest.raises(ValueError, match="held-out"):
        freeze_method(
            tmp_path, ["A"], [], {}, dict(reviewer="Codex", reason="No heldout")
        )


def test_unknown_or_incomplete_audit_never_becomes_zero_or_valid():
    rs = records()
    audit = labels(rs)
    audit["calls"][0]["features"].pop()
    with pytest.raises(ValueError, match="complete"):
        score_audit(rs, audit)


def test_empty_native_calls_have_zero_yield_but_undefined_validity_and_overlap():
    rs = [dict(r, features=[]) for r in records()]
    audit = labels(rs)
    for row in audit["calls"]:
        row["features"] = []
    result = score_audit(rs, audit)["prompts"]["A"]
    assert result["non_paraphrase_per_call"] == 0
    assert (
        result["semantic_validity"] is None and result["semantic_repeatability"] is None
    )


def test_final_method_is_frozen_from_complete_heldout_evidence_only(tmp_path):
    from feature_space_pilot.utility_validation.storage import freeze

    rs = records()
    audit = labels(rs)
    scores = score_audit(rs, audit)
    select_prompts(
        tmp_path,
        ["A", "B"],
        rs,
        audit,
        scores,
        dict(reviewer="Codex", reason="Screen", outcome_ids=["0", "1", "2", "3"]),
    )
    freeze(tmp_path / "split.json", dict(heldout_ids=[str(i) for i in range(4, 12)]))
    freeze(
        tmp_path / "protocol.json",
        dict(templates=candidate_templates(), generator=settings()),
    )
    hold = [
        dict(r, job_id="held_" + r["job_id"], outcome_id=str(int(r["outcome_id"]) + 4))
        for r in records()
    ]
    hold += [
        dict(r, job_id="more_" + r["job_id"], outcome_id=str(int(r["outcome_id"]) + 4))
        for r in hold
    ]
    decision = dict(
        reviewer="Codex",
        reason="Heldout semantic quality",
        outcome_ids=[str(i) for i in range(4, 12)],
    )
    method = freeze_method(tmp_path, ["A"], hold, labels(hold), decision)
    assert method["selected"] == ["A"] and method["uses_utilities"] is False
    assert method == freeze_method(tmp_path, ["A"], hold, labels(hold), decision)
    with pytest.raises(ValueError, match="held-out"):
        freeze_method(tmp_path, ["A"], hold[:-1], labels(hold[:-1]), decision)


def test_resume_keeps_historical_cost_snapshot_when_shared_ledger_has_advanced(
    tmp_path, monkeypatch
):
    from feature_space_pilot.utility_validation.screening import run_round

    monkeypatch.setattr(
        "feature_space_pilot.utility_validation.screening.round_preflight",
        lambda *a: dict(within_budget=True, authorized_usd=50, preflight_hash="fresh"),
    )
    monkeypatch.setattr(
        "feature_space_pilot.utility_validation.screening.plan_round",
        lambda *a: (tmp_path, []),
    )
    monkeypatch.setattr(
        "feature_space_pilot.environment.load_api_credentials", lambda *a: None
    )
    balances = iter([0.01, 0.02])
    monkeypatch.setattr(
        "feature_space_pilot.utility_validation.screening.execute",
        lambda *a, **k: dict(
            completed_calls=64,
            planned_calls=64,
            budget=dict(accounted_usd=next(balances)),
        ),
    )
    cfg = dict(
        capabilities_verified=True,
        generator={},
        prices={},
        approved_usd=50,
        output_root=str(tmp_path),
    )
    run_round(cfg, 1, execute_live=True, preflight_hash="fresh")
    before = (tmp_path / "round1/execution_result.json").read_bytes()
    run_round(cfg, 1, execute_live=True, preflight_hash="fresh")
    assert before == (tmp_path / "round1/execution_result.json").read_bytes()
