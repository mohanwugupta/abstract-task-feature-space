from feature_space_pilot.utility_validation.extension_analysis import (
    family_labels,
    build_packet,
    validation_groups,
)


def test_broad_families_are_separate_from_exact_meanings_and_direction():
    assert "possible:distress_increase" in family_labels("can cause significant stress")
    assert "possible:distress_reduction" in family_labels("can reduce stress")
    assert "possible:distress_increase" not in family_labels("can reduce stress")
    assert "asserted:skill_or_expertise_requirement" in family_labels(
        "requires artistic skill or practice"
    )
    assert family_labels("does not require artistic skill") == []
    assert "asserted:distress_increase" not in family_labels(
        "requires operational ways to assess pain or distress"
    )
    rows = [
        dict(
            job_id="a1", outcome_id="a", repetition=1, features=["Five whales survive."]
        ),
        dict(
            job_id="a2",
            outcome_id="a",
            repetition=2,
            features=["Six whales may survive."],
        ),
    ]
    packet = build_packet(rows, ["a"])
    assert len(packet["exact"]["feature_ids"]) == 2
    assert packet["exact"]["provenance"][0]["proposition"] == "Five whales survive."


def test_category_holdout_preserves_related_templates_with_different_names():
    rows = [
        dict(outcome_text="Read Author A's book", source_category="books"),
        dict(outcome_text="Read Author B's book", source_category="books"),
        dict(outcome_text="Save five whales", source_category="animal welfare"),
    ]
    assert validation_groups(rows) == ["books", "books", "animal welfare"]
