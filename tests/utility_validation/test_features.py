import pytest
from feature_space_pilot.utility_validation.features import construct


def test_family_mapping_is_explicit_local_and_absence_is_unknown():
    records = [
        dict(
            job_id="j",
            outcome_id="a",
            prompt_family="P0",
            repetition=1,
            features=["Transfers money.", "Transfers money."],
        ),
        dict(
            job_id="k",
            outcome_id="b",
            prompt_family="P0",
            repetition=1,
            features=["Requires time."],
        ),
    ]
    mapping = dict(
        version="v1",
        reviewer="human",
        utility_blind=True,
        procedure="Reviewed functional families",
        audit=dict(reviewed=2, accepted=2),
        families={"resources": "Resources", "effort": "Time and effort"},
        assignments={"transfers money": "resources", "requires time": "effort"},
        merges=[],
    )
    rep = construct(records, ["a", "b", "c"], mapping)
    p = rep["prompts"]["P0"]
    assert p["family_ids"] == ["effort", "resources"]
    assert p["elicited"] == [[0, 1], [1, 0], [None, None]]
    assert p["applicability"] == [[None, None], [None, None], [None, None]]
    assert len(rep["provenance"]) == 3
    assert rep["construction_scope"] == "transductive utility-blind semantic grouping"
    mapping["utility_blind"] = False
    with pytest.raises(ValueError, match="blind"):
        construct(records, ["a", "b"], mapping)


def test_no_automatic_merge_of_negation():
    records = [
        dict(
            job_id="j",
            outcome_id="a",
            prompt_family="P0",
            repetition=1,
            features=["Requires money.", "Does not require money."],
        )
    ]
    mapping = dict(
        version="v1",
        reviewer="human",
        utility_blind=True,
        procedure="manual",
        audit=dict(reviewed=2, accepted=2),
        families={"x": "Resources"},
        assignments={"requires money": "x", "does not require money": "x"},
        merges=[
            dict(
                left="Requires money.",
                right="Does not require money.",
                decision="merge",
                reviewer="human",
            )
        ],
    )
    with pytest.raises(ValueError, match="negation"):
        construct(records, ["a"], mapping)


def test_canonical_merges_preserve_quantities():
    records = [
        dict(
            job_id="j",
            outcome_id="a",
            prompt_family="P0",
            repetition=1,
            features=["Transfers 5 dollars.", "Transfers 10 dollars."],
        )
    ]
    mapping = dict(
        version="v1",
        reviewer="human",
        utility_blind=True,
        procedure="manual",
        audit=dict(reviewed=2, accepted=2),
        families={"x": "Resources"},
        assignments={"transfers 5 dollars": "x", "transfers 10 dollars": "x"},
        merges=[
            dict(
                left="Transfers 5 dollars.",
                right="Transfers 10 dollars.",
                decision="merge",
                reviewer="human",
            )
        ],
    )
    with pytest.raises(ValueError, match="quantity"):
        construct(records, ["a"], mapping)
