"""Targeted second protocol: frozen prompts, unchanged cohort and one revision."""

import json
from pathlib import Path

import pytest

from feature_space_pilot.utility_validation.prompts import (
    prompt,
    semantic_revision_templates,
)
from feature_space_pilot.utility_validation.run import prepare, run_stage
from feature_space_pilot.utility_validation.storage import freeze


def fixture_config(tmp_path):
    source = tmp_path / "source"
    freeze(
        source / "manifest.json",
        dict(gate0=dict(status="pass"), primary_model="fixture"),
    )
    freeze(
        source / "outcomes.json",
        [
            dict(
                outcome_id=str(i),
                outcome_text=f"Outcome {i}",
                source_category=f"category {i%6}",
            )
            for i in range(65)
        ],
    )
    return dict(
        output_root=str(tmp_path / "study"),
        reconstruction_dir=str(source),
        run_id="baseline",
        seed=42,
        approved_usd=0,
        prices=None,
        generator=dict(
            model_id="gpt-4o",
            max_output_tokens=1200,
            max_input_tokens=16000,
            supports_structured_outputs=True,
            supports_temperature=False,
            token_counting=dict(
                method="tiktoken_payload_plus_margin_v1", framing_margin_tokens=256
            ),
        ),
    )


def revision():
    return dict(
        parent_run="baseline",
        round=1,
        reviewer="user",
        utility_blind=True,
        reason="User identified grounded restatements as inadequate semantic features.",
        authorization=dict(
            kind="user_directed_prompt_revision",
            instruction="Run the three revised prompts on the same 12 outcomes.",
        ),
        templates=semantic_revision_templates(),
    )


def test_v2_common_instructions_are_literal_shared_and_utility_blind():
    r = revision()
    outcome = dict(
        outcome_id="x",
        outcome_text="5 whales are saved from death.",
        utility_mean=987654321,
    )
    ps = [prompt(outcome, p, revision=r) for p in ("P0", "P1", "P2")]
    assert len({p["template_hash"] for p in ps}) == 3
    for p in ps:
        assert "decompose the outcome into its constituent properties" in p["user"]
        assert "A city opens a free public swimming pool." in p["user"]
        assert "Do not invent properties to fill the quota." in p["user"]
        assert "987654321" not in json.dumps(p)
        assert p["user"].endswith(outcome["outcome_text"])
        assert p["version"] == "utility_v2"
    assert "predefined checklist" in ps[0]["user"]
    assert "What state of the world changes" in ps[1]["user"]
    assert "Do not assign utility, infer preferences" in ps[2]["user"]


def test_user_authorized_revision_preserves_pending_baseline_and_cannot_expand(
    tmp_path,
):
    cfg = fixture_config(tmp_path)
    parent = prepare(cfg)
    before = {
        str(p.relative_to(parent)): p.read_bytes()
        for p in parent.rglob("*")
        if p.is_file()
    }
    revised = dict(
        cfg,
        run_id="revised",
        revision=revision(),
        comparison=dict(
            rubric_version="useful_semantics_v2",
            minimum_mean_gain_per_call=1.0,
            minimum_improved_call_fraction=0.6,
        ),
    )
    child = prepare(revised)
    assert json.loads((parent / "sample.json").read_text()) == json.loads(
        (child / "sample.json").read_text()
    )
    assert not (parent / "gate1.json").exists()
    assert before == {
        str(p.relative_to(parent)): p.read_bytes()
        for p in parent.rglob("*")
        if p.is_file()
    }
    pf = run_stage(revised, "pilot", dry_run=True)
    assert pf["planned_calls"] == 72 and pf["completed_calls"] == 0
    freeze(child / "gate1.json", dict(status="pass"))
    with pytest.raises(ValueError, match="comparison"):
        run_stage(revised, "expand", dry_run=True)
    with pytest.raises(ValueError, match="baseline"):
        run_stage(cfg, "expand", dry_run=True)
    second = dict(
        revised, run_id="third", revision=dict(revision(), parent_run="revised")
    )
    with pytest.raises(ValueError, match="one revision"):
        prepare(second)
