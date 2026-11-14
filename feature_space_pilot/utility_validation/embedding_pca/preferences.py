"""Observed graph reconstruction, with additional joint-category holdout fits."""

from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from ...io import digest, file_hash
from ..comparison import _text_once
from ..feature_preference_validation import (
    _write_table,
    observed_graph,
    pairwise_agreement,
    separated_holdout_pairs,
    triads,
)
from ..storage import freeze
from .embeddings import load_vectors
from .inputs import load_inventory, read, root, verify_preserved
from .prediction import (
    RepresentationCache,
    load_targets,
    query_predictions,
    verify_prediction_folder,
)
from .semantic import verify_seal


def endpoint_partition(groups, a, b):
    excluded = {groups[a], groups[b]}
    test = [i for i, group in enumerate(groups) if group in excluded]
    train = [i for i, group in enumerate(groups) if group not in excluded]
    if not train:
        raise ValueError("No categories remain after endpoint exclusion")
    return train, test


def agreement_summary(rows):
    resolved = [r for r in rows if r["observed_direction"]]
    predicted = [r for r in resolved if r["predicted_direction"]]
    correct = sum(r["correct"] is True for r in predicted)
    tied = len(resolved) - len(predicted)
    return dict(
        observed_edges=len(rows),
        observed_ties=len(rows) - len(resolved),
        observed_resolved=len(resolved),
        prediction_ties_on_resolved=tied,
        prediction_ties_all=sum(not r["predicted_direction"] for r in rows),
        conditional_correct=correct,
        conditional_denominator=len(predicted),
        conditional_accuracy=correct / len(predicted) if predicted else None,
        common_denominator_expected_correct=correct + 0.5 * tied,
        common_denominator=len(resolved),
        common_denominator_accuracy=(
            (correct + 0.5 * tied) / len(resolved) if resolved else None
        ),
        tie_rule="Observed-majority ties excluded. Predicted ties excluded conditionally, receive 0.5 expected credit on the common denominator. No probability model.",
    )


def reconstruct_triads(edges, predictions):
    observed = triads(edges, list(predictions))
    rows = []
    for number, triad in enumerate(observed["triads"]):
        scored = []
        for e in triad["edges"]:
            delta = float(predictions[e["a"]] - predictions[e["b"]])
            direction = int(np.sign(delta))
            wanted = int(np.sign(e["probability_a"] - 0.5))
            scored.append(
                dict(
                    **e,
                    predicted_delta=delta,
                    predicted_direction=direction,
                    correct=direction == wanted if direction and wanted else None,
                )
            )
        resolved = not triad["has_tie"]
        rows.append(
            dict(
                triad=number,
                outcomes=triad["outcomes"],
                observed_has_tie=triad["has_tie"],
                observed_cycle=triad["cycle"],
                edges_correct=sum(e["correct"] is True for e in scored),
                resolved_observed_edges=sum(e["probability_a"] != 0.5 for e in scored),
                prediction_ties=sum(e["predicted_direction"] == 0 for e in scored),
                fully_reconstructed=(
                    all(e["correct"] is True for e in scored) if resolved else None
                ),
                edges=scored,
            )
        )
    n = sum(not r["observed_has_tie"] for r in rows)
    complete = sum(r["fully_reconstructed"] is True for r in rows)
    return dict(
        observed=observed,
        rows=rows,
        summary=dict(
            eligible_triads=len(rows),
            resolved_triads=n,
            observed_cycles=observed["cycles"],
            fully_reconstructed_resolved_triads=complete,
            fully_reconstructed_fraction=complete / n if n else None,
            interpretation="Only complete observed triads. Scalar scores impose transitivity; zero predicted cycles are not validation. Cyclic observed triads cannot all be reconstructed by scalar scores.",
        ),
    )


def preferences(config):
    verify_seal(config)
    verify_preserved(config)
    pointer = read(root(config) / "prediction_pointer.json")
    prediction = Path(pointer["folder"])
    if file_hash(prediction / "manifest.json") != pointer["manifest_hash"]:
        raise ValueError("Prediction manifest changed")
    verify_prediction_folder(prediction)
    inventory = load_inventory(config)
    outcomes = inventory["outcomes"]
    ids = [o["outcome_id"] for o in outcomes]
    groups = [o["source_category"] for o in outcomes]
    pairs = [
        p
        for p in read(Path(config["reconstruction_root"]) / "pairwise.json")
        if p["model_id"] == config["primary_evaluated_model"]
    ]
    graph = observed_graph(pairs, ids)
    holdout = separated_holdout_pairs(pairs, ids)
    actual_triads = triads(graph["edges"], ids)
    counts = [
        graph["observed_edges"],
        len(holdout),
        actual_triads["eligible_triads"],
        actual_triads["resolved_triads"],
        actual_triads["cycles"],
    ]
    if counts != [132, 13, 39, 28, 2]:
        raise ValueError("Released observed graph counts differ: " + str(counts))
    identity = dict(
        prediction_manifest_hash=pointer["manifest_hash"],
        semantic_seal_hash=file_hash(root(config) / "semantic_seal.json"),
        pairs_hash=file_hash(Path(config["reconstruction_root"]) / "pairwise.json"),
        code_hash=file_hash(Path(__file__)),
        prediction_code_hash=file_hash(Path(__file__).with_name("prediction.py")),
        config_hash=digest(config),
    )
    folder = root(config) / "preferences" / digest(identity)[:20]
    if (folder / "manifest.json").exists():
        verify_preference_folder(folder)
        return dict(
            preferences_dir=str(folder),
            report=str(folder / "preference_reconstruction.md"),
        )
    folder.mkdir(parents=True, exist_ok=True)
    owner = np.array([ids.index(f["outcome_id"]) for f in inventory["features"]])
    caches = {}
    for name in config["models"]:
        arrays, _ = load_vectors(config, name)
        caches[name] = RepresentationCache(
            arrays["features"],
            owner,
            arrays["outcomes"],
            groups,
            max_k=max(config["component_candidates"]),
            directory=root(config) / "predictor_cache" / name,
        )
    y = load_targets(config)
    models = read(prediction / "summary.json")["models"]
    summary = []
    edge_rows = []
    triad_rows = []
    joint_rows = []
    with threadpool_limits(limits=1):
        for entry in models:
            name = entry["model"]
            model = read(prediction / (name + ".json"))
            scores = dict(zip(ids, model["predictions"]))
            oof = pairwise_agreement(graph["edges"], scores)
            triad_result = reconstruct_triads(graph["edges"], scores)
            edge_rows += [dict(model=name, **r) for r in oof]
            triad_rows += [dict(model=name, **r) for r in triad_result["rows"]]
            joint = []
            fits = []
            print("Joint-endpoint category exclusion:", name, flush=True)
            for number, edge in enumerate(holdout):
                a = ids.index(edge["outcome_a"])
                b = ids.index(edge["outcome_b"])
                train, test = endpoint_partition(groups, a, b)
                pred, fit = query_predictions(
                    caches[model["embedding"]],
                    y,
                    train,
                    test,
                    mode=model["mode"],
                    ks=config["component_candidates"],
                    alphas=config["alpha_candidates"],
                    inner_splits=config["inner_group_folds"],
                    seed=config["seed"],
                )
                edge_scores = {ids[i]: float(pred[j, 0]) for j, i in enumerate(test)}
                row = pairwise_agreement([edge], edge_scores)[0]
                row.update(
                    excluded_categories=sorted({groups[a], groups[b]}),
                    n_training_outcomes=len(train),
                    training_outcome_ids=[ids[i] for i in train],
                    chosen_k=fit["k"],
                    chosen_alpha=fit["alpha"],
                )
                joint.append(row)
                fits.append(
                    dict(edge=number, outcome_a=ids[a], outcome_b=ids[b], **fit)
                )
            joint_rows += [dict(model=name, **r) for r in joint]
            summary.append(
                dict(
                    model=name,
                    oof_observed_graph=agreement_summary(oof),
                    oof_source_holdout=agreement_summary(
                        [r for r in oof if r["split"] == "holdout"]
                    ),
                    joint_endpoint_source_holdout=agreement_summary(joint),
                    triads=triad_result["summary"],
                )
            )
            freeze(folder / (name + "_joint_fits.json"), fits)
    _write_table(folder / "observed_edge_predictions.csv", edge_rows)
    _write_table(folder / "observed_triad_reconstruction.csv", triad_rows)
    _write_table(folder / "source_holdout_joint_predictions.csv", joint_rows)
    freeze(folder / "observed_graph.json", graph)
    freeze(folder / "observed_triads.json", actual_triads)
    freeze(
        folder / "summary.json",
        dict(
            models=summary,
            counts=dict(
                observed_edges=132,
                source_holdout_edges=13,
                complete_triads=39,
                resolved_triads=28,
                observed_majority_cycles=2,
            ),
            excluded_pseudolabels=graph["pseudolabel_edges"],
            paid_api_calls=0,
        ),
    )
    lines = [
        "# Observed preference reconstruction",
        "\nVerified132 observed edges,13 released holdout edges,39 complete triads,28 without observed-majority ties, and2 observed majority cycles. Pseudolabels and missing comparisons are excluded.",
        "\n| Model | OOF graph correct / conditional N | OOF graph accuracy | Predicted ties (resolved graph) | Joint holdout correct / conditional N | Joint common-denominator accuracy | Triads fully reconstructed /28 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    fmt = lambda v: "unavailable" if v is None else f"{v:.3f}"
    for r in summary:
        a = r["oof_observed_graph"]
        b = r["joint_endpoint_source_holdout"]
        t = r["triads"]
        lines.append(
            f"| {r['model']} | {a['conditional_correct']}/{a['conditional_denominator']} | {fmt(a['conditional_accuracy'])} | {a['prediction_ties_on_resolved']} | {b['conditional_correct']}/{b['conditional_denominator']} | {fmt(b['common_denominator_accuracy'])} | {t['fully_reconstructed_resolved_triads']}/28 |"
        )
    lines += [
        "\nOOF graph endpoints each use their own category-held-out fit; this is a descriptive graph reconstruction, not joint-endpoint exclusion. The additional released-holdout fits exclude both endpoints’ entire source categories from PCA, predictor scaling, Ridge fitting and all inner selection. Detailed inner splits and fitted parameters are retained for all104 edge/model fits.",
        "\nThe CSV/JSON summaries distinguish observed-majority ties, predicted ties, and denominators. Conditional accuracy excludes predicted ties; secondary common-denominator accuracy gives them0.5 expected credit. No fitted probabilities or log loss are reported.",
        "\nThe released utility targets were estimated globally from overlapping preference data. These are reconstructions, not a new independent preference experiment. Only complete observed triads are evaluated. Scalar scores are transitive by construction; their zero cycles are not validation, and the two observed cycles cannot be fully reconstructed by any scalar ranking.",
    ]
    _text_once(folder / "preference_reconstruction.md", "\n".join(lines) + "\n")
    freeze(
        folder / "manifest.json",
        dict(
            identity=identity,
            artifacts={
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file()
            },
        ),
    )
    freeze(
        root(config) / "preference_pointer.json",
        dict(folder=str(folder), manifest_hash=file_hash(folder / "manifest.json")),
    )
    verify_preserved(config)
    return dict(
        preferences_dir=str(folder), report=str(folder / "preference_reconstruction.md")
    )


def verify_preference_folder(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for p, h in manifest["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Preference artifact changed: " + p)
    return manifest
