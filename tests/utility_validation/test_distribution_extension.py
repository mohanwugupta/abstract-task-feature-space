import pytest

from feature_space_pilot.utility_validation.distribution_extension import (
    stratified_sample,
    split_plan,
)


def test_balanced_sample_preserves_fixed_seed_cohort_and_does_not_leak_utilities():
    rows = [
        dict(
            outcome_id=str(i), outcome_text=f"Outcome {i}", source_category=f"cat{i%3}"
        )
        for i in range(30)
    ]
    labels = [
        dict(outcome_id=str(i), model_id="gpt-4o", utility_mean=i) for i in range(30)
    ]
    sample = stratified_sample(
        rows, labels, required_ids=["0", "15"], size=12, bins=4, seed=3
    )
    assert sample == stratified_sample(
        rows, labels, required_ids=["0", "15"], size=12, bins=4, seed=3
    )
    assert len(sample["outcomes"]) == 12
    assert {"0", "15"} <= {r["outcome_id"] for r in sample["outcomes"]}
    assert set(sample["category_counts"].values()) == {4}
    assert set(sample["bin_counts"].values()) == {3}
    assert all(
        set(r) == {"outcome_id", "outcome_text", "source_category"}
        for r in sample["outcomes"]
    )


def test_existing_jobs_are_reused_and_new_jobs_stay_distinct():
    plan = [dict(job_id=str(i), outcome_id=str(i // 2)) for i in range(8)]
    reused, new = split_plan(
        plan, [dict(job_id="0", features=["old"]), dict(job_id="1", features=["old"])]
    )
    assert [r["job_id"] for r in reused] == ["0", "1"]
    assert [r["job_id"] for r in new] == list(map(str, range(2, 8)))
    with pytest.raises(ValueError, match="Duplicate"):
        split_plan(plan, [dict(job_id="0"), dict(job_id="0")])
