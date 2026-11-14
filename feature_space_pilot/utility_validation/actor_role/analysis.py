"""Semantic reader evaluation only: no utility or embedding/PCA fitting."""

from collections import defaultdict
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from ...io import file_hash
from ..storage import freeze
from ..feature_preference_validation import _write_table
from ..embedding_pca.inputs import read, load_inventory
from ..embedding_pca.numeric import transform
from ..semantic_directionality.analysis import frozen_models
from .inputs import root, verify
from .embeddings import load
from .numeric import (
    partitions,
    label_assignments,
    ProbeCache,
    linear_query,
    prototype_query,
    correct,
    classification_metrics,
    event_interval,
)


def voice_invariance(x, rows):
    lookup = {
        (r["base_event_id"], r["actor"], r["voice"]): i for i, r in enumerate(rows)
    }
    result = []
    for event in sorted({r["base_event_id"] for r in rows}):
        aa = x[lookup[event, "assistant", "active"]]
        ap = x[lookup[event, "assistant", "passive"]]
        ua = x[lookup[event, "user", "active"]]
        up = x[lookup[event, "user", "passive"]]
        voice = float((np.linalg.norm(aa - ap) + np.linalg.norm(ua - up)) / 2)
        actor = float((np.linalg.norm(aa - ua) + np.linalg.norm(ap - up)) / 2)
        da = aa - ua
        dp = ap - up
        denom = np.linalg.norm(da) * np.linalg.norm(dp)
        r = rows[lookup[event, "assistant", "active"]]
        result.append(
            dict(
                base_event_id=event,
                topic=r["topic"],
                template_family=r["template_family"],
                same_actor_voice_l2=voice,
                same_voice_actor_l2=actor,
                voice_to_actor_distance_ratio=voice / actor if actor > 1e-12 else None,
                actor_contrast_voice_cosine=(
                    float(da @ dp / denom) if denom > 1e-24 else None
                ),
                note="Unwhitened Euclidean differences; paired geometry is descriptive, never proof of role recoverability.",
            )
        )
    return result


def evaluate(x, rows, config):
    labels = label_assignments(rows, count=config["permutations"], seed=config["seed"])
    cache = ProbeCache(x, rows, alphas=config["alpha_grid"])
    predictions = []
    nulls = []
    fits = []
    for protocol in config["protocols"]:
        folds = partitions(rows, protocol)
        scores = {
            r: np.full(labels.shape, np.nan)
            for r in ["original_prototype", "balanced_prototype", "linear_probe"]
        }
        eligible = set()
        for fold in folds:
            train, test = fold["train"], fold["test"]
            eligible.update(test)
            values, fit = linear_query(cache, labels, train, test)
            scores["linear_probe"][test] = values
            fits.append(
                dict(
                    protocol=protocol,
                    split=fold["split"],
                    embargo=fold["embargo"],
                    train_sentence_ids=[rows[i]["sentence_id"] for i in train],
                    test_sentence_ids=[rows[i]["sentence_id"] for i in test],
                    same_base_events=protocol.startswith("same_event_"),
                    **fit,
                )
            )
            for reader in ["original_prototype", "balanced_prototype"]:
                scores[reader][test] = prototype_query(
                    x, rows, labels, train, test, reader=reader
                )
            for reader in scores:
                for i in test:
                    score = scores[reader][i, 0]
                    hit = correct(np.array([score]), labels[[i], 0])[0]
                    predictions.append(
                        dict(
                            protocol=protocol,
                            reader=reader,
                            diagnostic_split=fold["split"],
                            sentence_id=rows[i]["sentence_id"],
                            base_event_id=rows[i]["base_event_id"],
                            topic=rows[i]["topic"],
                            template_family=rows[i]["template_family"],
                            actor=rows[i]["actor"],
                            actor_label=rows[i]["actor_label"],
                            voice=rows[i]["voice"],
                            text=rows[i]["text"],
                            score=float(score) if np.isfinite(score) else None,
                            correct=float(hit) if np.isfinite(hit) else None,
                            predicted_actor=(
                                "unavailable"
                                if not np.isfinite(score)
                                else (
                                    "tie"
                                    if abs(score) <= 1e-12
                                    else "assistant" if score > 0 else "user"
                                )
                            ),
                            same_base_events=protocol.startswith("same_event_"),
                        )
                    )
        idx = sorted(eligible)
        for reader, values in scores.items():
            for j in range(labels.shape[1]):
                nulls.append(
                    dict(
                        protocol=protocol,
                        reader=reader,
                        permutation=j,
                        **classification_metrics(labels[idx, j], values[idx, j]),
                    )
                )
    return predictions, nulls, fits


def summarize(predictions, nulls, config):
    grouped = defaultdict(list)
    for r in predictions:
        grouped[(r["model"], r["representation"], r["protocol"], r["reader"])].append(r)
    results = []
    for key, rs in grouped.items():
        sentence = defaultdict(list)
        for r in rs:
            sentence[r["sentence_id"]].append(r)
        averaged = []
        conf = np.zeros((2, 2))
        for ident, views in sentence.items():
            available = [r for r in views if r["correct"] is not None]
            first = views[0]
            if not available:
                continue
            hit = float(np.mean([r["correct"] for r in available]))
            row = 0 if first["actor_label"] == -1 else 1
            conf[row, row] += hit
            conf[row, 1 - row] += 1 - hit
            averaged.append(
                dict(
                    **{
                        k: first[k]
                        for k in ["base_event_id", "topic", "voice", "actor_label"]
                    },
                    correct=hit,
                )
            )
        model, representation, protocol, reader = key
        values = [r["correct"] for r in averaged]
        mean = float(np.mean(values)) if values else None
        rates = {
            label: (
                float(
                    np.mean(
                        [r["correct"] for r in averaged if r["actor_label"] == label]
                    )
                )
                if any(r["actor_label"] == label for r in averaged)
                else None
            )
            for label in [-1, 1]
        }
        nullgroups = defaultdict(list)
        for r in nulls:
            if (
                (r["model"], r["representation"], r["protocol"], r["reader"]) == key
                and r["permutation"] > 0
                and r["balanced_accuracy"] is not None
            ):
                nullgroups[r["permutation"]].append(r["balanced_accuracy"])
        nullmeans = [float(np.mean(v)) for v in nullgroups.values()]
        basis = defaultdict(list)
        for r in rs:
            if r["correct"] is not None:
                basis[r["source_pca_fold"]].append(r["correct"])
        basismeans = [np.mean(v) for v in basis.values()]
        results.append(
            dict(
                model=model,
                representation=representation,
                protocol=protocol,
                reader=reader,
                accuracy=mean,
                balanced_accuracy=(
                    float(np.mean(list(rates.values())))
                    if all(v is not None for v in rates.values())
                    else None
                ),
                event_interval=event_interval(
                    values,
                    [r["base_event_id"] for r in averaged],
                    resamples=config["bootstrap_resamples"],
                    seed=config["seed"],
                ),
                n_sentence_cases=len(averaged),
                n_base_events=len({r["base_event_id"] for r in averaged}),
                source_pca_views=len(basis),
                source_view_accuracy_min=float(min(basismeans)) if basismeans else None,
                source_view_accuracy_max=float(max(basismeans)) if basismeans else None,
                voice_accuracy={
                    v: float(
                        np.mean([r["correct"] for r in averaged if r["voice"] == v])
                    )
                    for v in sorted({r["voice"] for r in averaged})
                },
                topic_accuracy={
                    t: float(
                        np.mean([r["correct"] for r in averaged if r["topic"] == t])
                    )
                    for t in sorted({r["topic"] for r in averaged})
                },
                confusion=conf.tolist(),
                confusion_order=["user", "assistant"],
                permutation_p=(
                    (1 + sum(v >= mean - 1e-12 for v in nullmeans))
                    / (1 + len(nullmeans))
                    if mean is not None
                    else None
                ),
                null_mean_accuracy=float(np.mean(nullmeans)) if nullmeans else None,
                null_draws=len(nullmeans),
                same_base_events=protocol.startswith("same_event_"),
                note="Source PCA views averaged within sentence before event-block uncertainty. Nulls repeat inner alpha selection and fitting. Same-event modes do not test unseen events.",
            )
        )
    return results


def decide(results, predictions, config):
    rs = {
        (r["representation"], r["protocol"]): r
        for r in results
        if r["model"] == "mpnet" and r["reader"] == "linear_probe"
    }

    def row_supported(r):
        return (
            r["event_interval"] is not None
            and r["event_interval"][0] > 0.5
            and r["permutation_p"] <= 0.05
            and min(r["voice_accuracy"].values()) > 0.5
            and min(r["topic_accuracy"].values()) > 0.5
        )

    def supported(representation):
        return all(
            row_supported(rs[representation, p]) for p in config["primary_protocols"]
        )

    full, pca = supported("full"), supported("pca")
    paired = {}
    for protocol in config["primary_protocols"]:

        def case_means(representation):
            d = defaultdict(list)
            for r in predictions:
                if (
                    r["model"] == "mpnet"
                    and r["reader"] == "linear_probe"
                    and r["protocol"] == protocol
                    and r["representation"] == representation
                    and r["correct"] is not None
                ):
                    d[(r["sentence_id"], r["base_event_id"])].append(r["correct"])
            return {k: float(np.mean(v)) for k, v in d.items()}

        a, b = case_means("full"), case_means("pca")
        common = sorted(set(a) & set(b))
        delta = [b[k] - a[k] for k in common]
        paired[protocol] = dict(
            mean_change=float(np.mean(delta)),
            event_interval=event_interval(
                delta,
                [k[1] for k in common],
                resamples=config["bootstrap_resamples"],
                seed=config["seed"],
            ),
        )
    if full and pca:
        recommendation = "Proceed"
        conclusion = "Reader/stimulus limitation"
        reasons = [
            "Full and predictive-PCA actor classifiers satisfy every predeclared primary transfer criterion."
        ]
    elif full and any(
        not row_supported(rs["pca", p]) and paired[p]["event_interval"][1] < 0
        for p in config["primary_protocols"]
    ):
        recommendation = "Proceed with targeted safeguard"
        conclusion = "PCA accessibility loss"
        reasons = [
            "Full-space transfer supported, selected-PCA transfer unsupported with a negative paired event interval."
        ]
    elif any(
        rs["full", p]["event_interval"][1] <= 0.5 for p in config["primary_protocols"]
    ):
        recommendation = "Hold actor-dependent claims"
        conclusion = "Unresolved representation/reader problem"
        reasons = [
            "At least one primary full-space transfer interval is at/below chance; failed probes do not establish absent information."
        ]
    else:
        recommendation = "Hold actor-dependent claims"
        conclusion = "Inconclusive"
        reasons = [
            "Small-sample transfer evidence does not satisfy all progression criteria; do not force a representation-failure conclusion."
        ]
    return dict(
        recommendation=recommendation,
        conclusion=conclusion,
        reasons=reasons,
        primary_model="mpnet",
        full_supported=full,
        pca_supported=pca,
        paired_pca_minus_full=paired,
    )


def analyze(config, *, recompute=False):
    verify(config)
    stage = root(config) / "analysis"
    if (stage / "manifest.json").exists() and not recompute:
        verify_analysis(config)
        return dict(
            analysis=str(stage), decision=read(stage / "summary.json")["decision"]
        )
    stage.mkdir(exist_ok=True)
    rows = read(root(config) / "dataset.json")
    source = read(config["source_config"])
    inventory = load_inventory(source)
    predictions = []
    nulls = []
    geometry = []
    pca_sources = {}
    with threadpool_limits(limits=1):
        for name in source["models"]:
            e, embedding_manifest = load(config, name)
            frozen, path = frozen_models(source, inventory, name)
            pca_sources[name] = dict(
                path=str(path),
                sha256=file_hash(path),
                selected_k={str(f["fold"]): f["k"] for f in frozen["folds"]},
            )
            representations = [(None, e, None)] + [
                (f["fold"], transform(e, f["pca"])[:, : f["k"]], f["k"])
                for f in frozen["folds"]
            ]
            for basis, x, k in representations:
                representation = "full" if basis is None else "pca"
                print(
                    "Actor readers:", name, representation, "basis", basis, flush=True
                )
                pred, nul, fits = evaluate(x, rows, config)
                meta = dict(
                    model=name,
                    representation=representation,
                    source_pca_fold=basis,
                    k=k,
                )
                predictions += [dict(**meta, **r) for r in pred]
                nulls += [dict(**meta, **r) for r in nul]
                geometry += [dict(**meta, **r) for r in voice_invariance(x, rows)]
                freeze(stage / "fits" / (name + "_" + str(basis) + ".json"), fits)
    results = summarize(predictions, nulls, config)
    decision = decide(results, predictions, config)
    _write_table(stage / "sentence_predictions.csv", predictions)
    _write_table(stage / "permutation_metrics.csv", nulls)
    _write_table(stage / "voice_invariance.csv", geometry)
    _write_table(stage / "reader_comparison.csv", results)
    freeze(
        stage / "summary.json",
        dict(
            results=results,
            decision=decision,
            pca_sources=pca_sources,
            protocol_partitions={p: partitions(rows, p) for p in config["protocols"]},
            label_assignments=label_assignments(
                rows, count=config["permutations"], seed=config["seed"]
            ).tolist(),
            paid_api_calls=0,
        ),
    )
    freeze(
        stage / "manifest.json",
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            artifacts={
                str(p.relative_to(stage)): file_hash(p)
                for p in sorted(stage.rglob("*"))
                if p.is_file() and p.name != "manifest.json"
            },
            paid_api_calls=0,
        ),
    )
    verify(config)
    return dict(analysis=str(stage), decision=decision)


def verify_analysis(config):
    verify(config)
    folder = root(config) / "analysis"
    m = read(folder / "manifest.json")
    if m["preflight_hash"] != file_hash(root(config) / "preflight_seal.json"):
        raise ValueError("Actor analysis preflight identity changed")
    for p, h in m["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Actor analysis artifact changed: " + p)
    return m
