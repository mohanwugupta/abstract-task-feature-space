"""Frozen PCA accessibility and one-feature sensitivity; never fit utilities."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ...io import file_hash, digest
from ..storage import freeze
from ..feature_preference_validation import _write_table
from ..embedding_pca.inputs import read, load_inventory, root as source_root
from ..embedding_pca.embeddings import load_vectors
from ..embedding_pca.prediction import verify_prediction_folder
from .inputs import root, verify
from .embeddings import load
from .numeric import (
    triplet_metrics,
    retention,
    alignment_probe,
    topic_sign_orders,
    block_interval,
    replacement_pool,
    score_change,
    gate_decision,
)


def validate_fold(fold, groups, owner):
    train, test = fold["train"], fold["test"]
    pca = fold["pca"]
    if set(train) & set(test) or set(train) | set(test) != set(range(len(groups))):
        raise ValueError("Predictive train/test partition required")
    if {groups[i] for i in train} & {groups[i] for i in test}:
        raise ValueError("Held-out category in PCA training")
    if (
        pca.get("training_outcomes") != sorted(train)
        or pca.get("training_feature_indices")
        != np.flatnonzero(np.isin(owner, train)).tolist()
    ):
        raise ValueError(
            "Predictive training sentence provenance required; no global descriptive PCA"
        )
    if pca["whiten"] or pca["coordinate_standardization"]:
        raise ValueError("Frozen PCA conventions changed")
    axes = np.asarray(pca["axes"], float)
    if fold["k"] > len(axes) or not np.allclose(
        axes @ axes.T, np.eye(len(axes)), atol=1e-8
    ):
        raise ValueError("Orthogonal predictive axes required")


def frozen_models(source, inventory, name):
    pointer = read(source_root(source) / "prediction_pointer.json")
    directory = Path(pointer["folder"])
    if file_hash(directory / "manifest.json") != pointer["manifest_hash"]:
        raise ValueError("Original predictive manifest changed")
    verify_prediction_folder(directory)
    model = read(directory / (name + "_feature_pca.json"))
    if (
        model["embedding"] != name
        or model["mode"] != "pca"
        or len(model["folds"]) != 30
    ):
        raise ValueError("Only original category-held-out feature-PCA models accepted")
    ids = [o["outcome_id"] for o in inventory["outcomes"]]
    owner = np.asarray([ids.index(f["outcome_id"]) for f in inventory["features"]])
    groups = [o["source_category"] for o in inventory["outcomes"]]
    for fold in model["folds"]:
        validate_fold(fold, groups, owner)
    return model, directory / (name + "_feature_pca.json")


def probe_summary(differences, rows, config):
    predictions = alignment_probe(differences, rows)
    orders = topic_sign_orders(rows)
    null = []
    for sign in orders:
        result = alignment_probe(differences * sign[:, None], rows)
        null.append(
            {
                s: (
                    float(
                        np.mean(
                            [
                                r["balanced_correct"]
                                for r in result
                                if r["stratum"] == s
                                and r["balanced_correct"] is not None
                            ]
                        )
                    )
                    if any(
                        r["stratum"] == s and r["balanced_correct"] is not None
                        for r in result
                    )
                    else None
                )
                for s in sorted({r["stratum"] for r in rows})
            }
        )
    return predictions, null


def summarize_probe(rows, null, config):
    result = []
    for stratum in sorted({r["stratum"] for r in rows}):
        selected = [r for r in rows if r["stratum"] == stratum]
        values = [r["balanced_correct"] for r in selected]
        valid = [v for v in values if v is not None]
        mean = float(np.mean(valid)) if valid else None
        nullvalues = [r[stratum] for r in null if r[stratum] is not None]
        result.append(
            dict(
                stratum=stratum,
                n_pairs=len(selected),
                n_available=len(valid),
                balanced_accuracy=mean,
                interval=block_interval(
                    values,
                    [r["topic"] for r in selected],
                    resamples=config["bootstrap_resamples"],
                    seed=config["seed"],
                ),
                exact_topic_sign_p=(
                    sum(v >= mean - 1e-12 for v in nullvalues) / len(nullvalues)
                    if mean is not None and nullvalues
                    else None
                ),
                null_mean_accuracy=float(np.mean(nullvalues)) if nullvalues else None,
                null_assignments=len(nullvalues),
                note="Five-topic conditional bootstrap;32 exhaustive block-sign assignments include identity. Global sign symmetry limits exact-p resolution. No fitted high-dimensional probe.",
            )
        )
    return result


def average_probes(probes, keys):
    grouped = defaultdict(list)
    for row in probes:
        grouped[tuple(row[k] for k in keys)].append(row)
    result = []
    for key, rows in grouped.items():
        available = [
            r["balanced_correct"] for r in rows if r["balanced_correct"] is not None
        ]
        result.append(
            dict(
                zip(keys, key),
                balanced_correct=float(np.mean(available)) if available else None,
                fold_views=len(rows),
            )
        )
    return result


def analyze(config, *, recompute=False):
    verify(config)
    stage = root(config) / "analysis"
    if (stage / "manifest.json").exists() and not recompute:
        verify_analysis(config)
        return dict(analysis=str(stage), summary=str(stage / "summary.json"))
    source = read(config["source_config"])
    inventory = load_inventory(source)
    data = read(root(config) / "dataset.json")
    pairs = data["pairs"]
    subs = data["substitutions"]
    ids = [r["outcome_id"] for r in inventory["outcomes"]]
    stage.mkdir(exist_ok=True)
    similarities = []
    probes = []
    null_rows = []
    retentions = []
    sensitivity = []
    summaries = {}
    fit_hashes = {}
    with threadpool_limits(limits=1):
        for name in source["models"]:
            print("Controlled diagnostics:", name, flush=True)
            vectors, manifest = load(config, name)
            old, oldmanifest = load_vectors(source, name)
            frozen, fit_path = frozen_models(source, inventory, name)
            fit_hashes[name] = file_hash(fit_path)
            delta = np.asarray(
                [
                    np.asarray(vectors[r["pair_id"] + ":original"], float)
                    - np.asarray(vectors[r["pair_id"] + ":reversal"], float)
                    for r in pairs
                ],
                float,
            )
            for r in pairs:
                m = triplet_metrics(
                    vectors[r["pair_id"] + ":original"],
                    vectors[r["pair_id"] + ":reversal"],
                    vectors[r["pair_id"] + ":paraphrase"],
                )
                similarities.append(dict(model=name, **r, **m))
            full, fullnull = probe_summary(delta, pairs, config)
            probes += [
                dict(model=name, representation="full", fold=None, k=None, **r)
                for r in full
            ]
            null_rows += [
                dict(model=name, representation="full", fold=None, permutation=j, **n)
                for j, n in enumerate(fullnull)
            ]
            by_rep = defaultdict(list)
            by_null = defaultdict(list)
            for fold in frozen["folds"]:
                axes = np.asarray(fold["pca"]["axes"], float)
                for label, k in [(str(k), k) for k in config["k_values"]] + [
                    ("selected", fold["k"])
                ]:
                    projected = delta @ axes[:k].T
                    pr, nul = probe_summary(projected, pairs, config)
                    by_rep[label].extend(pr)
                    by_null[label].append(nul)
                    probes += [
                        dict(
                            model=name,
                            representation=label,
                            fold=fold["fold"],
                            k=k,
                            **r
                        )
                        for r in pr
                    ]
                    null_rows += [
                        dict(
                            model=name,
                            representation=label,
                            fold=fold["fold"],
                            permutation=j,
                            **n
                        )
                        for j, n in enumerate(nul)
                    ]
                    for i, r in enumerate(pairs):
                        retentions.append(
                            dict(
                                model=name,
                                fold=fold["fold"],
                                representation=label,
                                k=k,
                                selected_k=fold["k"],
                                pair_id=r["pair_id"],
                                topic=r["topic"],
                                relation_class=r["relation_class"],
                                stratum=r["stratum"],
                                retained_squared_fraction=retention(delta[i], axes[:k]),
                                full_difference_norm=float(np.linalg.norm(delta[i])),
                                isotropic_dimension_reference=k / delta.shape[1],
                            )
                        )
            per_model = dict(
                full=summarize_probe(full, fullnull, config),
                projected={},
                paired_changes={},
            )
            full_lookup = {r["pair_id"]: r for r in full}
            for label, pr in by_rep.items():
                averaged = average_probes(pr, ["pair_id", "topic", "stratum"])
                aggregate_null = [
                    {
                        s: (
                            float(
                                np.mean(
                                    [
                                        fold[j][s]
                                        for fold in by_null[label]
                                        if fold[j][s] is not None
                                    ]
                                )
                            )
                            if any(fold[j][s] is not None for fold in by_null[label])
                            else None
                        )
                        for s in sorted({r["stratum"] for r in pairs})
                    }
                    for j in range(32)
                ]
                per_model["projected"][label] = summarize_probe(
                    averaged, aggregate_null, config
                )
                per_model["paired_changes"][label] = {}
                for s in sorted({r["stratum"] for r in pairs}):
                    rs = [r for r in averaged if r["stratum"] == s]
                    changes = [
                        (
                            r["balanced_correct"]
                            - full_lookup[r["pair_id"]]["balanced_correct"]
                            if r["balanced_correct"] is not None
                            and full_lookup[r["pair_id"]]["balanced_correct"]
                            is not None
                            else None
                        )
                        for r in rs
                    ]
                    per_model["paired_changes"][label][s] = dict(
                        mean_change=(
                            float(np.mean([v for v in changes if v is not None]))
                            if any(v is not None for v in changes)
                            else None
                        ),
                        interval=block_interval(
                            changes,
                            [r["topic"] for r in rs],
                            resamples=config["bootstrap_resamples"],
                            seed=config["seed"],
                        ),
                    )
            for sub in subs:
                i = ids.index(sub["outcome_id"])
                indices = [
                    j
                    for j, f in enumerate(inventory["features"])
                    if f["outcome_id"] == sub["outcome_id"]
                ]
                x = np.asarray(old["features"][indices], float)
                position = sub["within_bundle_index"]
                replacement = vectors[sub["substitution_id"] + ":replacement"]
                new_original = vectors[sub["substitution_id"] + ":original"]
                native_delta = float(np.max(np.abs(new_original - x[position])))
                if native_delta > 1e-6:
                    raise ValueError(
                        "Pinned native feature inference differs beyond padding/batching tolerance"
                    )
                a, b = replacement_pool(x, position, replacement)
                sentence_delta = replacement - x[position]
                if not np.allclose(b - a, sentence_delta / len(x), atol=1e-12):
                    raise ValueError("One-feature pooling dilution differs from1/n")
                for fold in frozen["folds"]:
                    own = i in fold["test"]
                    result = score_change(a, b, fold["pca"], fold["model"], k=fold["k"])
                    if (
                        own
                        and abs(
                            result["original_prediction"] - frozen["predictions"][i]
                        )
                        > config["tolerance"]
                    ):
                        raise ValueError("Frozen original OOF prediction failed replay")
                    axes = np.asarray(fold["pca"]["axes"])[: fold["k"]]
                    projected = axes @ sentence_delta
                    n = len(x)
                    expected = sub["expected_modified_minus_original"]
                    change = result["prediction_change"]
                    agreement = (
                        (
                            0.5
                            if abs(change) <= config["tolerance"]
                            else float(change * expected > 0)
                        )
                        if expected is not None
                        else None
                    )
                    sensitivity.append(
                        dict(
                            model=name,
                            substitution_id=sub["substitution_id"],
                            topic_id=sub["topic_id"],
                            outcome_id=sub["outcome_id"],
                            source_category=sub["source_category"],
                            relation_class=sub["relation_class"],
                            source_row_id=sub["source_row_id"],
                            original=sub["original"],
                            replacement=sub["replacement"],
                            fold=fold["fold"],
                            k=fold["k"],
                            own_category_held_out=own,
                            n_features=n,
                            expected_modified_minus_original=expected,
                            directional_agreement=agreement,
                            sentence_difference_norm=float(
                                np.linalg.norm(sentence_delta)
                            ),
                            projected_sentence_difference_norm=float(
                                np.linalg.norm(projected)
                            ),
                            pooled_pc_difference_norm=float(
                                np.linalg.norm(projected) / n
                            ),
                            pooling_norm_ratio=1 / n,
                            retained_squared_fraction=retention(sentence_delta, axes),
                            native_reencoding_max_difference=native_delta,
                            **result
                        )
                    )
            primary = [
                r
                for r in sensitivity
                if r["model"] == name and r["own_category_held_out"]
            ]
            if len(primary) != len(subs):
                raise ValueError(
                    "Each source outcome requires exactly one native held-out fold"
                )
            warranted = [r for r in primary if r["directional_agreement"] is not None]
            per_model["sensitivity"] = dict(
                n_substitutions=len(primary),
                n_warranted=len(warranted),
                agreement=(
                    float(np.mean([r["directional_agreement"] for r in warranted]))
                    if warranted
                    else None
                ),
                interval=block_interval(
                    [r["directional_agreement"] for r in warranted],
                    [r["source_category"] for r in warranted],
                    resamples=config["bootstrap_resamples"],
                    seed=config["seed"],
                ),
                basis="Primary = original outcome/category held out. Other29 fitted contexts are correlated exploratory sensitivity views, not independent preference tests.",
            )
            summaries[name] = per_model
    primary = summaries["mpnet"]
    strata = {
        r["stratum"]: dict(
            full_interval=r["interval"],
            selected_interval=next(
                x["interval"]
                for x in primary["projected"]["selected"]
                if x["stratum"] == r["stratum"]
            ),
            change_interval=primary["paired_changes"]["selected"][r["stratum"]][
                "interval"
            ],
        )
        for r in primary["full"]
    }
    decision = gate_decision(strata, primary["sensitivity"]["interval"])
    summaries["decision"] = decision
    _write_table(stage / "triplet_similarity.csv", similarities)
    _write_table(stage / "cross_topic_predictions.csv", probes)
    _write_table(stage / "topic_block_nulls.csv", null_rows)
    _write_table(stage / "pca_difference_retention.csv", retentions)
    _write_table(stage / "frozen_utility_sensitivity.csv", sensitivity)
    freeze(stage / "summary.json", summaries)
    freeze(
        stage / "manifest.json",
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            frozen_fit_hashes=fit_hashes,
            artifacts={
                p.name: file_hash(p)
                for p in sorted(stage.iterdir())
                if p.is_file() and p.name != "manifest.json"
            },
            paid_api_calls=0,
        ),
    )
    verify(config)
    return dict(
        analysis=str(stage),
        summary=str(stage / "summary.json"),
        recommendation=decision["recommendation"],
    )


def verify_analysis(config):
    verify(config)
    folder = root(config) / "analysis"
    manifest = read(folder / "manifest.json")
    if manifest["preflight_hash"] != file_hash(root(config) / "preflight_seal.json"):
        raise ValueError("Analysis belongs to another stimulus seal")
    for name, h in manifest["artifacts"].items():
        if file_hash(folder / name) != h:
            raise ValueError("Diagnostic result changed: " + name)
    return manifest
