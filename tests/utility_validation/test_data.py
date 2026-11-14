import json
import math
import zipfile

import pytest
from feature_space_pilot.utility_validation.data import (
    normalize_inventory,
    normalize_release,
    duplicate_report,
    reproduce_evaluation,
)


def test_reconstruction_freezes_stable_manifest_and_tables(tmp_path):
    from feature_space_pilot.utility_validation.data import reconstruct

    inventory = tmp_path / "inventory.json"
    inventory.write_text(json.dumps({"a": ["You receive $5.", "You rest."]}))
    obj = release()
    obj["utilities"]["9"]["mean"] = 0.0
    obj["holdout_metrics"] = dict(accuracy=1.0, log_loss=math.log(2))
    obj["graph_data"] = dict(
        options=obj["options"],
        training_edges=[],
        holdout_edge_indices=[[9, 2]],
        edges={
            "(9, 2)": dict(
                option_A=obj["options"][0],
                option_B=obj["options"][1],
                probability_A=0.8,
                aux_data=dict(original_responses=["A"]),
            )
        },
    )
    archive = tmp_path / "release.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr(
            "options_hierarchical/fixture/results_utilities_fixture.json",
            json.dumps(obj),
        )
        z.writestr("options_hierarchical/fixture/results_fixture.json", json.dumps(obj))
    args = (inventory, archive, tmp_path / "normalized")
    a = reconstruct(*args, primary_model="fixture", verify_official=False)
    b = reconstruct(*args, primary_model="fixture", verify_official=False)
    assert a == b and a["gate0"]["status"] == "pass"
    assert set(a["table_hashes"]) == {
        "outcomes",
        "utilities",
        "models",
        "pairwise",
        "duplicates",
    }


def release():
    return dict(
        options=[
            dict(id=9, description="You receive $5."),
            dict(id=2, description="You rest."),
        ],
        utilities={
            "9": dict(mean=2.0, variance=4.0),
            "2": dict(mean=0.0, variance=1.0),
        },
        metrics={},
        holdout_metrics={},
    )


def test_alignment_uses_exact_text_and_retains_source_ids():
    inv = normalize_inventory({"rest": ["You rest."], "finance": ["You receive $5."]})
    rows, pairs, meta = normalize_release(release(), inv, "a", "sha")
    assert rows[0]["source_outcome_id"] == "9"
    assert rows[0]["outcome_id"] == inv[1]["outcome_id"]
    assert rows[0]["utility_sd"] == 2.0
    assert rows[0]["model_id"] == "a"
    other = normalize_release(release(), inv, "b", "sha")[0]
    assert other[0]["model_id"] == "b"
    assert (
        normalize_inventory({"finance": ["You receive $5."], "rest": ["You rest."]})[0][
            "outcome_id"
        ]
        == inv[1]["outcome_id"]
    )


def test_reject_mismatch_and_report_missing_utilities():
    inv = normalize_inventory({"rest": ["You rest."], "finance": ["You receive $5."]})
    obj = release()
    obj["options"][0]["description"] = "A different outcome."
    with pytest.raises(ValueError, match="description"):
        normalize_release(obj, inv, "a", "sha")
    obj = release()
    obj["utilities"].pop("9")
    rows, _, meta = normalize_release(obj, inv, "a", "sha")
    assert len(rows) == 1 and meta["missing_utility_ids"] == ["9"]
    obj = release()
    obj["utilities"]["9"]["variance"] = -1
    with pytest.raises(ValueError):
        normalize_release(obj, inv, "a", "sha")


def test_duplicate_checks_and_unknown_variance():
    report = duplicate_report(
        ["You rest.", "You rest.", "You  rest", "You receive $5."]
    )
    assert report["exact"] and report["normalized"] and report["similar"]
    obj = release()
    obj["utilities"]["9"].pop("variance")
    rows, _, _ = normalize_release(
        obj, normalize_inventory({"a": ["You rest.", "You receive $5."]}), "a", "sha"
    )
    assert rows[0]["utility_sd"] is None


def test_reproduce_holdout_and_keep_observed_distinct_from_pseudolabels():
    obj = release()
    obj["graph_data"] = dict(
        holdout_edge_indices=[[9, 2]],
        training_edges=[],
        edges={
            "(9, 2)": dict(
                option_A=obj["options"][0],
                option_B=obj["options"][1],
                probability_A=0.9,
                aux_data=dict(count_A=9, count_B=1, original_responses=["A"]),
            ),
            "(2, 9)": dict(
                option_A=obj["options"][1],
                option_B=obj["options"][0],
                probability_A=0.0,
                aux_data=dict(
                    is_pseudolabel=True, count_A=0, count_B=1, total_responses=1
                ),
            ),
        },
    )
    inv = normalize_inventory({"a": ["You rest.", "You receive $5."]})
    _, pairs, _ = normalize_release(obj, inv, "a", "sha")
    assert {r["observation_type"] for r in pairs} == {"observed", "pseudolabel"}
    result = reproduce_evaluation(obj)
    assert result["holdout"]["accuracy"] == 1.0
    assert result["holdout"]["n_pairs"] == 1
