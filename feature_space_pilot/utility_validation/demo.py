"""Deterministic software fixture. No network, credential reads or model spending."""

import json
from pathlib import Path

import numpy as np

from ..io import digest, file_hash
from ..prompts import normalize_phrase
from .audit import evaluate_review, review_table, LABELS
from .generation import jobs, completed
from .reporting import analyze_study
from .storage import freeze


def run_demo(directory):
    implementation = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    directory = Path(directory) / "versions" / digest(implementation)[:20]
    freeze(directory / "demo_version.json", implementation)
    rng = np.random.default_rng(17)
    x = rng.integers(0, 2, size=(60, 10))
    labels = [
        "Transfers monetary resources",
        "Requires time",
        "Affects personal health",
        "Affects other people",
        "Depends on a future contingency",
        "Involves a social relationship",
        "Creates an obligation",
        "Changes access to education",
        "Changes control of a resource",
        "Affects a habitat",
    ]
    outcomes = [
        dict(
            outcome_id=f"synthetic_{i:02d}",
            outcome_text=f"Synthetic possible outcome {i}: "
            + "; ".join(labels[k].lower() for k in range(10) if x[i, k])
            + ".",
            source_category=f"Synthetic category {i%6}",
        )
        for i in range(60)
    ]
    settings = dict(
        model_id="synthetic-fixture-no-api",
        max_output_tokens=500,
        max_input_tokens=16000,
        supports_structured_outputs=True,
        supports_temperature=False,
        token_counting=dict(
            method="provider_count_required_v1", framing_margin_tokens=256
        ),
    )
    plan = jobs(outcomes, settings)
    index = {row["outcome_id"]: i for i, row in enumerate(outcomes)}
    for job in plan:
        i = index[job["outcome_id"]]
        columns = [k for k in range(10) if x[i, k]]
        # Deterministic prompt differences are artificial, not a model-quality claim.
        if job["prompt_family"] == "P0":
            columns = [k for k in columns if k != 9]
        if job["prompt_family"] == "P1":
            columns = [k for k in columns if k != 8]
        phrases = [labels[k] + "." for k in columns][:8]
        raw = json.dumps(
            dict(
                outcome_id=job["outcome_id"],
                features=[dict(proposition=p) for p in phrases],
            )
        )
        usage = dict(
            input_tokens=0,
            output_tokens=0,
            finish_reason="stop",
            response_model="synthetic-fixture-no-api",
        )
        path = directory / "raw" / (job["job_id"] + "_1.json")
        receipt = dict(
            job=job,
            attempt=1,
            ticket="SYNTHETIC_NO_RESERVATION",
            raw=raw,
            usage=usage,
            response_hash=digest([raw, usage]),
            raw_path=str(path),
            synthetic=True,
        )
        freeze(path, receipt)
    records = completed(directory)
    freeze(directory / "generated_features.json", records)
    table = review_table([r for r in records if index[r["outcome_id"]] < 12], outcomes)
    for row in table:
        row.update({k: "0" for k in LABELS})
        row.update(grounded="1", reviewer="SYNTHETIC_LABEL_FIXTURE")
    gate = evaluate_review(table, recurring_properties=True, reusable_features=True)
    gate["synthetic"] = True
    freeze(directory / "synthetic_review_labels.json", table)
    mapping = dict(
        version="synthetic_v1",
        reviewer="SYNTHETIC_GROUPING_FIXTURE",
        utility_blind=True,
        procedure="Artificial known families for engineering tests only.",
        audit=dict(reviewed=10, accepted=10),
        families={f"f{k}": label for k, label in enumerate(labels)},
        assignments={
            normalize_phrase(label): f"f{k}" for k, label in enumerate(labels)
        },
        merges=[],
    )
    weights = np.array([3, -2, 1, 0.5, 0.25, 0.125, 0, 0, 0, 0])
    utility = x @ weights + rng.normal(0, 0.005, size=60)
    utilities = [
        dict(
            outcome_id=row["outcome_id"],
            model_id="synthetic-evaluated-fixture",
            utility_mean=float(utility[i]),
        )
        for i, row in enumerate(outcomes)
    ]
    vectors = x @ rng.normal(size=(10, 12)) + rng.normal(0, 0.3, size=(60, 12))
    embeddings = dict(
        model_id="SYNTHETIC_VECTORS_NOT_A_PRETRAINED_MODEL",
        pretrained=True,
        utility_blind=True,
        synthetic=True,
        source="Artificial embedding import contract fixture, not empirical evidence",
        rows=[
            dict(
                outcome_id=row["outcome_id"],
                text_hash=digest(row["outcome_text"]),
                vector=vectors[i].tolist(),
            )
            for i, row in enumerate(outcomes)
        ],
    )
    freeze(directory / "synthetic_embeddings.json", embeddings)
    snapshot, results = analyze_study(
        directory,
        outcomes,
        utilities,
        records,
        mapping,
        {r["outcome_id"]: f"g{i//2}" for i, r in enumerate(outcomes)},
        directory / "synthetic_embeddings.json",
        gate,
        primary_model="synthetic-evaluated-fixture",
        synthetic=True,
        resamples=99,
    )
    return dict(
        run_dir=str(snapshot),
        synthetic=True,
        generation_calls=0,
        api_spending_usd=0,
        fixture_outputs=len(records),
        recommendation=results["recommendation"],
    )
