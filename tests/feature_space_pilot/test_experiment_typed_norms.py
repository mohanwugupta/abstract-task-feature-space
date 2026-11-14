"""A supplied label from another grammatical sense is not a benchmark recovery."""

import copy
import numpy as np
import pytest

from feature_space_pilot.experiments.typed_norms import typed_correspondence
from feature_space_pilot.full.bank import build_bank
from feature_space_pilot.experiments.banks import separate_banks
from test_experiment_banks import generation, item


def fixture():
    stimulus = item(
        "h",
        "event",
        source_dataset="vinson_2008",
        source_text="pull",
        selection_stratum="actionN",
    )
    gs = [generation("h", ["requires force"], f, 0) for f in ("P0", "P1", "P2")]
    jobs = [
        {k: g[k] for k in ("job_id", "item_id", "prompt_family", "replicate")}
        for g in gs
    ]
    bank = separate_banks([stimulus], gs, build_bank(gs))["human"]
    raw = dict(
        features=["force", "attractiveness"],
        items=[
            dict(item="pull", stratum="actionN", index=1),
            dict(item="pull", stratum="actionV", index=2),
        ],
        weights=[[5, 0], [0, 7]],
    )
    semantic = dict(
        inventory=dict(
            items=[stimulus],
            comparison_cap=10,
            propositions=[dict(item_id="h", proposition_id="p", text="requires force")],
            norm_features=[
                dict(item_id="h", human_id="right", label="force"),
                dict(item_id="h", human_id="wrong", label="attractiveness"),
            ],
            origins=[
                dict(
                    item_id="h",
                    proposition_id="p",
                    generation_job_id=g["job_id"],
                    raw_feature_index=0,
                    prompt_family=g["prompt_family"],
                    replicate=0,
                )
                for g in gs
            ],
        ),
        records=[
            dict(
                item_id="h",
                parse_status="ok",
                record_hash="fixture",
                results=[
                    dict(
                        proposition_id="p", matches=["wrong"], related=[], uncertain=[]
                    )
                ],
            )
        ],
    )
    return [stimulus], bank, gs, jobs, semantic, raw


def test_other_sense_labels_are_audited_and_not_recovered():
    args = fixture()
    before = copy.deepcopy(args)
    result = typed_correspondence(*args, replicates=1)
    assert result["available"] and result["source_inventory_issues"] == 1
    assert all(r["coordinate_recall"] == 0 for r in result["coordinate_recovery"])
    assert all(r["cosine"] is None for r in result["concept_scores"])
    assert result["inventory_audit"][0]["unexpected_target_labels"] == [
        "attractiveness"
    ]
    assert args == before


def test_correct_type_match_and_unscored_generations_remain_distinct():
    args = fixture()
    args[4]["records"][0]["results"][0]["matches"] = ["right"]
    result = typed_correspondence(*args, replicates=1)
    assert all(r["coordinate_recall"] == 1 for r in result["coordinate_recovery"])
    assert all(r["cosine"] == pytest.approx(1) for r in result["concept_scores"])
    args[4]["records"] = []
    missing = typed_correspondence(*args, replicates=1)
    assert all(r["coordinate_recall"] is None for r in missing["coordinate_recovery"])
    assert all(r["unscored_units"] == 1 for r in missing["concept_scores"])


def test_unavailable_raw_norms_never_become_an_invented_primary_metric():
    args = fixture()
    args = list(args)
    args[-1] = None
    result = typed_correspondence(*args, replicates=1)
    assert not result["available"] and result["primary_recovery"] is None


def test_report_marks_type_audit_and_unscored_scope_explicitly():
    from feature_space_pilot.experiments.reports import typed_report_section

    result = typed_correspondence(*fixture(), replicates=1)
    text = typed_report_section(result)
    assert "word and grammatical type" in text
    assert "other-sense" in text and "not precision" in text
    assert "0.0%" in text and "unavailable" in text
    assert "unavailable" in typed_report_section(dict(available=False))
