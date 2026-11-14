import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from feature_space_pilot.utility_validation.run import prepare, run_stage
from feature_space_pilot.utility_validation.reporting import load_embeddings
from feature_space_pilot.utility_validation.storage import freeze


def test_offline_stage_gates_and_frozen_inputs(tmp_path, monkeypatch):
    def no_network(*a, **k):
        raise AssertionError("Offline stages must never access the network")

    monkeypatch.setattr("urllib.request.urlopen", no_network)
    data = tmp_path / "data"
    outcomes = [
        dict(outcome_id=str(i), outcome_text=f"Outcome {i}", source_category=f"c{i%6}")
        for i in range(65)
    ]
    freeze(data / "outcomes.json", outcomes)
    freeze(
        data / "manifest.json",
        dict(gate0=dict(status="pass"), primary_model="fixture", source="synthetic"),
    )
    cfg = dict(
        output_root=str(tmp_path / "study"),
        reconstruction_dir=str(data),
        run_id="v1",
        seed=42,
        generator=dict(
            model_id="gpt-4o",
            max_output_tokens=300,
            max_input_tokens=9000,
            supports_structured_outputs=True,
            supports_temperature=False,
            token_counting=dict(
                method="tiktoken_payload_plus_margin_v1", framing_margin_tokens=256
            ),
        ),
        approved_usd=0,
        prices=None,
    )
    run = prepare(cfg)
    sample = json.loads((run / "sample.json").read_text())
    pf = run_stage(cfg, "pilot", dry_run=True)
    assert pf["planned_calls"] == 72 and pf["authorized_usd"] == 0
    with pytest.raises(ValueError, match="Gate 1"):
        run_stage(cfg, "expand", dry_run=True)
    with pytest.raises(ValueError, match="budget"):
        run_stage(cfg, "pilot", execute_live=True)
    with pytest.raises(ValueError, match="72"):
        run_stage(cfg, "analyze-pilot")
    assert sample == json.loads((prepare(cfg) / "sample.json").read_text())
    from feature_space_pilot.environment import load_api_credentials

    loaded = []
    monkeypatch.setattr(
        "feature_space_pilot.environment.load_api_credentials",
        lambda config: loaded.append(config),
    )
    monkeypatch.setattr(
        "feature_space_pilot.utility_validation.run.execute",
        lambda *a, **k: {"executed": True},
    )
    cfg.update(
        approved_usd=1,
        capabilities_verified=True,
        prices=dict(
            model_id="gpt-4o",
            revision="fixture",
            input_per_million=1.0,
            output_per_million=1.0,
            verified_at="fixture",
            source_url="fixture",
        ),
    )
    approved = run_stage(cfg, "pilot", dry_run=True)
    assert loaded == []
    assert run_stage(
        cfg, "pilot", execute_live=True, preflight_hash=approved["preflight_hash"]
    )["executed"]
    assert len(loaded) == 1
    cfg["generator"]["max_output_tokens"] = 301
    with pytest.raises(ValueError, match="Immutable"):
        prepare(cfg)


def test_embedding_import_requires_exact_texts_and_fixed_pretrained_identity(tmp_path):
    rows = [
        dict(outcome_id="a", outcome_text="You rest."),
        dict(outcome_id="b", outcome_text="You work."),
    ]
    from feature_space_pilot.io import digest

    obj = dict(
        model_id="fixed-pretrained-snapshot",
        pretrained=True,
        utility_blind=True,
        source="offline export",
        rows=[
            dict(
                outcome_id=r["outcome_id"],
                text_hash=digest(r["outcome_text"]),
                vector=[i, 1],
            )
            for i, r in enumerate(rows)
        ],
    )
    p = tmp_path / "vectors.json"
    p.write_text(json.dumps(obj))
    x, meta = load_embeddings(p, rows)
    assert (
        x.tolist() == [[0, 1], [1, 1]]
        and meta["model_id"] == "fixed-pretrained-snapshot"
    )
    obj["rows"][0]["text_hash"] = "wrong"
    p.write_text(json.dumps(obj))
    with pytest.raises(ValueError, match="text"):
        load_embeddings(p, rows)


def test_missing_utilities_drop_identical_cohort_for_every_model(tmp_path, monkeypatch):
    from feature_space_pilot.io import digest
    from feature_space_pilot.utility_validation.reporting import analyze_study

    monkeypatch.setattr(
        "feature_space_pilot.utility_validation.figures.render_figures",
        lambda *a, **k: None,
    )
    rng = np.random.default_rng(99)
    x = rng.integers(0, 2, size=(60, 3))
    rows = [dict(outcome_id=str(i), outcome_text=f"Outcome {i}") for i in range(60)]
    records = [
        dict(
            job_id=f"j{i}{p}",
            outcome_id=str(i),
            prompt_family=p,
            repetition=1,
            features=[f"Property {k}." for k in range(3) if x[i, k]],
            generator="fixture",
        )
        for i in range(60)
        for p in ("P0", "P1", "P2")
    ]
    mapping = dict(
        version="v1",
        reviewer="fixture",
        utility_blind=True,
        procedure="fixture grouping",
        audit=dict(reviewed=3, accepted=3),
        families={str(k): f"Family {k}" for k in range(3)},
        assignments={f"property {k}": str(k) for k in range(3)},
        merges=[],
    )
    utility = [
        dict(
            outcome_id=str(i), model_id="fixture", utility_mean=float(x[i] @ [3, -2, 1])
        )
        for i in range(1, 60)
    ]
    vectors = tmp_path / "vectors.json"
    freeze(
        vectors,
        dict(
            model_id="pretrained-fixture",
            pretrained=True,
            utility_blind=True,
            source="fixture",
            rows=[
                dict(
                    outcome_id=r["outcome_id"],
                    text_hash=digest(r["outcome_text"]),
                    vector=x[i].tolist(),
                )
                for i, r in enumerate(rows)
            ],
        ),
    )
    _, result = analyze_study(
        tmp_path,
        rows,
        utility,
        records,
        mapping,
        {str(i): f"g{i//2}" for i in range(60)},
        vectors,
        dict(status="pass"),
        primary_model="fixture",
        resamples=9,
    )
    assert result["n_outcomes"] == 59 and result["dropped"] == [
        dict(outcome_id="0", reasons=["missing utility"])
    ]
    assert all(len(model["predictions"]) == 59 for model in result["models"].values())


def test_synthetic_cli_end_to_end_and_resumable(tmp_path):
    command = [
        sys.executable,
        "-m",
        "feature_space_pilot.utility_validation.run",
        "--demo",
        "--output-root",
        str(tmp_path / "demo"),
    ]
    p = subprocess.run(command, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr
    result = json.loads(p.stdout)
    run = Path(result["run_dir"])
    assert (run / "UTILITY_FEATURE_VALIDATION_REPORT.md").exists()
    assert "SYNTHETIC" in (run / "UTILITY_FEATURE_VALIDATION_REPORT.md").read_text()
    assert len(list((run / "figures").glob("*.png"))) == 4
    assert len(json.loads((run / "generated_features.json").read_text())) == 360
    extensions = {".json", ".png", ".svg", ".pdf", ".csv", ".md"}
    before = {
        str(p.relative_to(run)): p.read_bytes()
        for p in run.rglob("*")
        if p.suffix in extensions
    }
    second = subprocess.run(command, capture_output=True, text=True)
    assert second.returncode == 0, second.stderr
    assert json.loads(second.stdout)["run_dir"] == str(run)
    assert before == {
        str(p.relative_to(run)): p.read_bytes()
        for p in run.rglob("*")
        if p.suffix in extensions
    }
