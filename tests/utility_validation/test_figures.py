from feature_space_pilot.utility_validation.figures import render_figures


def test_unreviewed_pilot_figure_needs_no_utility_labels(tmp_path):
    records = [
        dict(
            outcome_id="a",
            prompt_family=p,
            repetition=1,
            features=["Transfers resources."],
        )
        for p in ("P0", "P1", "P2")
    ]
    render_figures(
        tmp_path,
        dict(synthetic=False, gate1=dict(status="pending")),
        records,
        [dict(outcome_id="a", outcome_text="You receive $10.")],
        {},
        prompt_only=True,
    )
    assert [p.name for p in (tmp_path / "figures").glob("*.png")] == [
        "01_prompt_comparison.png"
    ]
    assert (tmp_path / "figure_manifest.json").exists()
