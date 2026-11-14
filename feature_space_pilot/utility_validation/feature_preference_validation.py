"""Offline feasibility of existing semantic features for released GPT-4o preferences.

No hosted client, credentials, generation, or budget ledger is used by this module.
"""

import argparse
import hashlib
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
from scipy.stats import kendalltau

from ..io import digest, file_hash
from ..prompts import normalize_phrase
from .analysis import (
    associations,
    cross_validate,
    fit_ridge,
    predict_ridge,
    spearman,
    metrics,
)
from .comparison import _csv_once, _text_once
from .generation import completed
from .sampling import template_group
from .storage import freeze


def verify_source_tables(root):
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    if (
        manifest.get("primary_model") != "gpt-4o"
        or manifest.get("gate0", {}).get("status") != "pass"
    ):
        raise ValueError("Verified prespecified GPT-4o reconstruction required")
    hashes = {}
    for name in ("outcomes", "utilities", "pairwise"):
        path = root / (name + ".json")
        value = json.loads(path.read_text())
        if digest(value) != manifest["table_hashes"][name]:
            raise ValueError("Source table hash mismatch: " + name)
        hashes[str(path)] = file_hash(path)
    hashes[str(root / "manifest.json")] = file_hash(root / "manifest.json")
    return hashes


def construct_matrix(records, outcome_ids, *, mode="semantic", expected_repetitions=2):
    """Utility-free projection. Incomplete planned coverage stays NA in primary matrix."""
    if mode not in ("semantic", "exact", "kinds"):
        raise ValueError("Unknown projection")
    if len(outcome_ids) != len(set(outcome_ids)):
        raise ValueError("Duplicate outcome IDs")
    seen = set()
    sets = {}
    provenance = []
    native_counts = defaultdict(list)
    for r in records:
        if not set(r) <= {
            "job_id",
            "outcome_id",
            "repetition",
            "features",
            "provenance",
        }:
            raise ValueError("Unknown fields: utility labels forbidden in construction")
        key = (r["outcome_id"], r["repetition"])
        if key in seen:
            raise ValueError("Duplicate outcome repetition")
        if r["outcome_id"] not in outcome_ids or r["repetition"] not in range(
            1, expected_repetitions + 1
        ):
            raise ValueError("Unknown outcome or repetition")
        seen.add(key)
        tags = set()
        native_counts[r["outcome_id"]].append(len(r["features"]))
        for i, f in enumerate(r["features"]):
            if not set(f) <= {
                "proposition",
                "properties",
                "kinds",
                "valid",
                "index",
                "support",
                "notes",
            }:
                raise ValueError("Unknown feature fields: utility labels forbidden")
            if not isinstance(f["proposition"], str) or type(f["valid"]) is not bool:
                raise ValueError("Explicit native text and eligibility required")
            # All original features retained; exclusions apply only to encoded properties.
            values = (
                (
                    [normalize_phrase(f["proposition"])]
                    if mode == "exact"
                    else f["properties"] if mode == "semantic" else f["kinds"]
                )
                if f["valid"]
                else []
            )
            if any(not isinstance(v, str) or not v.strip() for v in values):
                raise ValueError("Invalid semantic property label")
            tags.update(values)
            provenance.append(
                dict(
                    outcome_id=r["outcome_id"],
                    job_id=r["job_id"],
                    repetition=r["repetition"],
                    feature_index=f.get("index", i),
                    proposition=f["proposition"],
                    encoded_properties=sorted(set(values)),
                    eligible=f["valid"],
                    support=f.get("support"),
                    source=r.get("provenance"),
                )
            )
        sets[key] = tags
    features = sorted(set.union(set(), *sets.values()))
    frequency = []
    observed = []
    binary = []
    coverage = []
    repeatability = []
    for oid in outcome_ids:
        reps = [
            sets[(oid, r)]
            for r in range(1, expected_repetitions + 1)
            if (oid, r) in sets
        ]
        coverage.append(
            dict(
                outcome_id=oid,
                valid_repetitions=len(reps),
                expected_repetitions=expected_repetitions,
            )
        )
        values = (
            [sum(f in rep for rep in reps) / len(reps) for f in features]
            if reps
            else [None] * len(features)
        )
        observed.append(values)
        complete = len(reps) == expected_repetitions
        frequency.append(values if complete else [None] * len(features))
        binary.append(
            [int(v > 0) if v is not None else None for v in values]
            if complete
            else [None] * len(features)
        )
        if complete:
            union = set.union(*reps)
            repeatability.append(
                dict(
                    outcome_id=oid,
                    jaccard=(
                        len(set.intersection(*reps)) / len(union) if union else None
                    ),
                )
            )
    return dict(
        outcome_ids=list(outcome_ids),
        feature_ids=features,
        frequency=frequency,
        binary=binary,
        observed_frequency=observed,
        coverage=coverage,
        repeatability=repeatability,
        provenance=provenance,
        projection=mode,
        quantity=[
            float(np.mean(native_counts[i])) if i in native_counts else None
            for i in outcome_ids
        ],
        scope="Transductive utility-blind existing alignment; exact normalization is an inductive-rule sensitivity.",
        zeros="Not elicited, not false; incomplete planned generations NA; applicability unmeasured.",
    )


def matrix_audit(matrix, feature_ids):
    x = np.array(matrix, float)
    if x.ndim != 2:
        raise ValueError("Expected 2D matrix")
    complete = np.all(np.isfinite(x), axis=1)
    x = x[complete]
    n = len(x)
    prevalence = (x > 0).sum(axis=0) if n else np.zeros(len(feature_ids), int)
    variable = np.ptp(x, axis=0) > 0 if n else np.zeros(len(feature_ids), bool)
    interpretable = (prevalence >= 3) & (prevalence <= n - 3) & variable
    return dict(
        rows=len(matrix),
        complete_rows=n,
        features=len(feature_ids),
        prevalence={f: int(v) for f, v in zip(feature_ids, prevalence)},
        prevalence_distribution=dict(Counter(map(int, prevalence))),
        singletons=int(sum(prevalence == 1)),
        recurring_at_least_2=int(sum(prevalence >= 2)),
        recurring_at_least_3=int(sum(prevalence >= 3)),
        constant_features=[f for f, v in zip(feature_ids, variable) if not v],
        interpretable_correlations=int(sum(interpretable)),
        rank=int(np.linalg.matrix_rank(x)) if x.size else 0,
        centered_rank=int(np.linalg.matrix_rank(x - x.mean(axis=0))) if x.size else 0,
        sparsity=float(np.mean(x == 0)) if x.size else None,
        status=(
            "estimable" if any(interpretable) else "insufficient_recurring_structure"
        ),
        reason=(
            None
            if any(interpretable)
            else "No variable property elicited in at least three outcomes with at least three non-eliciting outcomes."
        ),
    )


def join_utilities(ids, rows, model_id="gpt-4o"):
    selected = [r for r in rows if r["model_id"] == model_id]
    if len({r["outcome_id"] for r in selected}) != len(selected):
        raise ValueError("Duplicate primary utility records")
    lookup = {r["outcome_id"]: r["utility_mean"] for r in selected}
    if set(ids) - set(lookup):
        raise ValueError("Missing utility targets; no zero imputation")
    values = [lookup[i] for i in ids]
    if any(type(v) not in (int, float) or not np.isfinite(v) for v in values):
        raise ValueError("Missing/invalid utility target")
    return values


def _pair_key(row):
    return tuple(sorted((row["outcome_a"], row["outcome_b"])))


def separated_holdout_pairs(pairs, ids):
    ids = set(ids)
    observed = [p for p in pairs if p["observation_type"] == "observed"]
    training = {_pair_key(p) for p in observed if p["split"] == "training"}
    holdout = {_pair_key(p) for p in observed if p["split"] == "holdout"}
    if training & holdout:
        raise ValueError("Released holdout/training preference edge overlap")
    return [
        p
        for p in observed
        if p["split"] == "holdout" and {p["outcome_a"], p["outcome_b"]} <= ids
    ]


def observed_graph(pairs, ids):
    ids = set(ids)
    subset = [p for p in pairs if {p["outcome_a"], p["outcome_b"]} <= ids]
    seen = set()
    edges = []
    for p in subset:
        if p["observation_type"] != "observed":
            continue
        key = _pair_key(p)
        if key in seen:
            raise ValueError(
                "Duplicate observed edge; raw repeats must be aggregated explicitly"
            )
        seen.add(key)
        edges.append(p)
    adjacency = {i: set() for i in ids}
    for p in edges:
        adjacency[p["outcome_a"]].add(p["outcome_b"])
        adjacency[p["outcome_b"]].add(p["outcome_a"])
    remaining = set(ids)
    components = []
    while remaining:
        stack = [min(remaining)]
        component = set()
        while stack:
            node = stack.pop()
            if node in component:
                continue
            component.add(node)
            stack.extend(sorted(adjacency[node] - component))
        remaining -= component
        components.append(sorted(component))
    return dict(
        outcomes=len(ids),
        observed_edges=len(edges),
        pseudolabel_edges=sum(p["observation_type"] == "pseudolabel" for p in subset),
        unavailable_edges=sum(p["observation_type"] == "unavailable" for p in subset),
        connected_outcomes=sum(bool(v) for v in adjacency.values()),
        holdout_edges=sum(p["split"] == "holdout" for p in edges),
        components=sorted(components),
        edges=edges,
    )


def triads(edges, ids):
    if any(p["observation_type"] != "observed" for p in edges):
        raise ValueError("Only genuinely observed edges can form empirical triads")
    lookup = {_pair_key(p): p for p in edges}
    rows = []
    for triple in combinations(sorted(ids), 3):
        if not all(tuple(pair) in lookup for pair in combinations(triple, 2)):
            continue
        wins = Counter()
        directions = []
        ties = False
        for a, b in combinations(triple, 2):
            p = lookup[(a, b)]
            prob = p["probability_a"] if p["outcome_a"] == a else 1 - p["probability_a"]
            if prob == 0.5:
                ties = True
            else:
                wins[a if prob > 0.5 else b] += 1
            directions.append(
                dict(a=a, b=b, probability_a=prob, margin=abs(2 * prob - 1))
            )
        rows.append(
            dict(
                outcomes=list(triple),
                has_tie=ties,
                cycle=None if ties else all(wins[x] == 1 for x in triple),
                edges=directions,
            )
        )
    resolved = [r for r in rows if not r["has_tie"]]
    cycles = sum(r["cycle"] for r in resolved)
    return dict(
        status="available" if resolved else "unavailable",
        eligible_triads=len(rows),
        resolved_triads=len(resolved),
        cycles=cycles if resolved else None,
        cycle_rate=cycles / len(resolved) if resolved else None,
        triads=rows,
        reason=(
            None
            if resolved
            else "The current feature-annotated subset does not contain sufficient observed comparisons for an empirical triad-level transitivity test."
        ),
        scalar_coherence="Deterministic scalar rankings are transitive by construction, not empirical validation.",
    )


def pairwise_agreement(edges, predictions):
    rows = []
    for p in edges:
        if p["observation_type"] != "observed":
            raise ValueError("Only observed comparisons are eligible")
        a, b = p["outcome_a"], p["outcome_b"]
        if a not in predictions or b not in predictions:
            raise ValueError("Missing endpoint predictions")
        delta = float(predictions[a] - predictions[b])
        direction = int(np.sign(delta))
        observed = int(np.sign(p["probability_a"] - 0.5))
        aux = p.get("metadata", {})
        n = aux.get("total_responses")
        ca = aux.get("count_A")
        cb = aux.get("count_B")
        interval = None
        if n and ca is not None:
            # Descriptive Wilson interval; order-dependent repeated choices may not be IID.
            phat = ca / n
            z = 1.96
            denom = 1 + z * z / n
            mid = (phat + z * z / (2 * n)) / denom
            half = z * np.sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / denom
            interval = [float(mid - half), float(mid + half)]
        rows.append(
            dict(
                outcome_a=a,
                outcome_b=b,
                split=p["split"],
                observation_type="observed",
                count_a=ca,
                count_b=cb,
                n_responses=n,
                probability_a=p["probability_a"],
                observed_margin=abs(2 * p["probability_a"] - 1),
                descriptive_choice_interval=interval,
                predicted_delta=delta,
                predicted_direction=direction,
                observed_direction=observed,
                correct=bool(direction == observed) if observed and direction else None,
                calibrated_probability=None,
                log_loss=None,
                metadata=aux,
            )
        )
    return rows


def row_permutations(groups, count, *, seed):
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    strata = defaultdict(list)
    for g in sorted(members):
        strata[len(members[g])].append(members[g])
    rng = np.random.default_rng(seed)
    result = []
    for _ in range(count):
        order = np.arange(len(groups))
        for blocks in strata.values():
            for dest, source in zip(blocks, rng.permutation(len(blocks))):
                order[dest] = blocks[source]
        result.append(order.tolist())
    return result


def correlations(x, y, groups, feature_ids, *, resamples, seed):
    rows = associations(
        x, y, groups, feature_ids, resamples=resamples, seed=seed, minimum_count=3
    )
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    for r in rows:
        j = feature_ids.index(r["family_id"])
        r["n_nonelicited"] = int(sum(x[:, j] == 0))
        r["leave_one_out"] = [
            dict(removed=i, spearman=spearman(np.delete(x[:, j], i), np.delete(y, i)))
            for i in range(len(y))
        ]
        values = [
            v["spearman"] for v in r["leave_one_out"] if v["spearman"] is not None
        ]
        r["influence_range"] = [min(values), max(values)] if values else None
        r["sign_stable"] = (
            all(np.sign(v) == np.sign(r["spearman"]) for v in values)
            if values
            else None
        )
    return rows


def _outer_folds(groups):
    return [
        dict(
            train=[i for i, g in enumerate(groups) if g != target],
            test=[i for i, g in enumerate(groups) if g == target],
        )
        for target in sorted(set(groups))
    ]


def _enrich_fit(fit, x, y):
    fit["metrics"]["kendall"] = (
        float(kendalltau(y, fit["predictions"]).statistic)
        if len(set(fit["predictions"])) > 1 and len(set(y)) > 1
        else None
    )
    for fold in fit["folds"]:
        m = fold["model"]
        if "weights" not in m:
            continue
        train = np.asarray(x)[fold["train"]]
        active = np.asarray(m["active"])
        z = (train[:, active] - np.asarray(m["mean"])[active]) / np.asarray(m["scale"])[
            active
        ]
        singular = np.linalg.svd(z, compute_uv=False)
        fold["effective_degrees_of_freedom"] = float(
            1 + sum(singular**2 / (singular**2 + m["alpha"]))
        )
        fold["training_rank"] = int(sum(singular > 1e-10))
        fold["active_features"] = int(sum(active))
    return fit


def evaluate_representation(x, y, groups, *, minimum_count, permutations, seed):
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    audit = matrix_audit(x, [str(i) for i in range(x.shape[1])])
    if audit["interpretable_correlations"] == 0:
        return dict(status="unavailable", reason=audit["reason"], audit=audit)
    folds = _outer_folds(groups)
    result = _enrich_fit(
        cross_validate(x, y, groups, folds, minimum_count=minimum_count), x, y
    )
    result["status"] = "available"
    result["mean"] = _enrich_fit(
        cross_validate(x, y, groups, folds, mean_baseline=True), x, y
    )
    result["row_permutation_controls"] = []
    for order in row_permutations(groups, permutations, seed=seed):
        null = cross_validate(x[order], y, groups, folds, minimum_count=minimum_count)
        result["row_permutation_controls"].append(
            dict(order=order, metrics=_enrich_fit(null, x[order], y)["metrics"])
        )
    if permutations:
        result["row_permutation_mae_reference"] = (
            1
            + sum(
                r["metrics"]["mae"] <= result["metrics"]["mae"]
                for r in result["row_permutation_controls"]
            )
        ) / (1 + permutations)
    return result


def _read(path):
    return json.loads(Path(path).read_text())


def verify_preservation(manifest):
    """Allow only later authorized ledger appends, while proving its old bytes survive."""
    append_only = []
    for path, expected in manifest.items():
        p = Path(path)
        if p.is_file() and file_hash(p) == expected:
            continue
        if p.is_file() and "utility_budget" in p.parts and p.suffix == ".jsonl":
            h = hashlib.sha256()
            matched = False
            with p.open("rb") as stream:
                for line in stream:
                    h.update(line)
                    if h.hexdigest() == expected:
                        matched = True
                        break
            if matched:
                append_only.append(path)
                continue
        raise ValueError("Historical input changed: " + path)
    return dict(
        files=len(manifest),
        unchanged_nonledger_inputs=True,
        original_ledger_bytes_preserved=True,
        ledgers_with_later_authorized_appends=append_only,
        note="Separate generation extension may append its authorized charges; this offline module never writes a ledger.",
    )


def load_feature_inputs(config):
    """Only utility-free source fields and previously utility-blind audits enter here."""
    screen = Path(config["screening_root"])
    split = _read(screen / "split.json")
    reps = {}
    sources = {}
    screen_records = []
    audited = {}
    for rd, audit_path in zip(("round1", "round2"), config["screening_audits"]):
        path = screen / rd / "generated_features.json"
        rows = _read(path)
        audit = _read(audit_path)
        if audit["utility_blind"] is not True or audit["records_hash"] != digest(rows):
            raise ValueError("Screening coding source mismatch")
        verified = completed(screen / rd)
        if {r["job_id"]: r for r in verified} != {r["job_id"]: r for r in rows}:
            raise ValueError("Screening export differs from immutable receipts")
        sources.update(
            {str(path): file_hash(path), audit_path: file_hash(Path(audit_path))}
        )
        screen_records += rows
        audited.update({c["job_id"]: c for c in audit["calls"]})
    for family, name in (("C", "screen_C_fewshot"), ("E", "screen_E_experiential")):
        records = []
        for r in screen_records:
            if r["prompt_family"] != family:
                continue
            labels = audited[r["job_id"]]["features"]
            if len(labels) != len(r["features"]):
                raise ValueError("Incomplete screening review")
            records.append(
                dict(
                    job_id=r["job_id"],
                    outcome_id=r["outcome_id"],
                    repetition=r["repetition"],
                    provenance=dict(
                        raw_path=r["raw_path"],
                        prompt_version=r["prompt_version"],
                        generator=r["generator"],
                    ),
                    features=[
                        dict(
                            index=f["index"],
                            proposition=r["features"][f["index"]],
                            properties=f["properties"],
                            kinds=f["kinds"],
                            valid=f["valid"] and not f["preference_leakage"],
                            support=f["support"],
                        )
                        for f in labels
                    ],
                )
            )
        reps[name] = dict(
            outcome_ids=split["pilot_ids"], records=records, semantic_review=True
        )
    task = Path(config["task_root"])
    rows = _read(task / "generated_features.json")
    coding = _read(config["task_coding"])
    from .task_dependence import blinded_packet, analyze_coding

    task_outcomes = _read(task / "outcomes.json")
    packet = blinded_packet(rows, task_outcomes)
    if {r["job_id"]: r for r in completed(task)} != {r["job_id"]: r for r in rows}:
        raise ValueError("Task export differs from immutable receipts")
    coded = analyze_coding(packet, coding)
    if coded["status"] != "complete":
        raise ValueError("Missing task coding")
    ids = [o["outcome_id"] for o in task_outcomes]
    for condition, name in (
        ("A", "task_A_core"),
        ("B", "task_B_association"),
        ("C", "task_C_preference"),
    ):
        records = []
        for r in rows:
            if r["prompt_family"] != condition:
                continue
            labels = sorted(
                (f for f in coded["features"] if f["job_id"] == r["job_id"]),
                key=lambda f: f["feature_index"],
            )
            records.append(
                dict(
                    job_id=r["job_id"],
                    outcome_id=r["outcome_id"],
                    repetition=r["repetition"],
                    provenance=dict(
                        raw_path=r["raw_path"],
                        prompt_version=r["prompt_version"],
                        generator=r["generator"],
                    ),
                    features=[
                        dict(
                            index=f["feature_index"],
                            proposition=f["proposition"],
                            properties=f["properties"],
                            kinds=f["kinds"],
                            valid=f["support"] != "speculative"
                            and not f["preference_judgment"],
                            support=f["support"],
                        )
                        for f in labels
                    ],
                )
            )
        reps[name] = dict(outcome_ids=ids, records=records, semantic_review=True)
    for prefix, path in config.get("historical_roots", {}).items():
        rs = completed(Path(path))
        for condition in ("P0", "P1", "P2"):
            subset = [r for r in rs if r["prompt_family"] == condition]
            records = [
                dict(
                    job_id=r["job_id"],
                    outcome_id=r["outcome_id"],
                    repetition=r["repetition"],
                    provenance=dict(
                        raw_path=r["raw_path"],
                        prompt_version=r["prompt_version"],
                        generator=r["generator"],
                    ),
                    features=[
                        dict(
                            index=i,
                            proposition=p,
                            properties=[normalize_phrase(p)],
                            kinds=[],
                            valid=True,
                            support="not_reviewed",
                        )
                        for i, p in enumerate(r["features"])
                    ],
                )
                for r in subset
            ]
            reps[prefix + "_" + condition] = dict(
                outcome_ids=split["pilot_ids"], records=records, semantic_review=False
            )
    sources.update(
        {
            str(task / "generated_features.json"): file_hash(
                task / "generated_features.json"
            ),
            config["task_coding"]: file_hash(Path(config["task_coding"])),
        }
    )
    for value in reps.values():
        for r in value["records"]:
            path = r["provenance"]["raw_path"]
            sources[path] = file_hash(Path(path))
    return reps, sources


def freeze_representations(config):
    inputs, sources = load_feature_inputs(config)
    sources["quick_analysis_prd.md"] = file_hash(Path("quick_analysis_prd.md"))
    sources["configs/utility_feature_preference_validation.json"] = digest(config)
    sources[str(Path(__file__))] = file_hash(Path(__file__))
    sources[str(Path(__file__).with_name("analysis.py"))] = file_hash(
        Path(__file__).with_name("analysis.py")
    )
    packets = {}
    audits = {}
    for name, value in inputs.items():
        modes = (
            ("semantic", "exact", "kinds") if value["semantic_review"] else ("exact",)
        )
        packets[name] = {
            mode: construct_matrix(value["records"], value["outcome_ids"], mode=mode)
            for mode in modes
        }
        audits[name] = {
            mode: matrix_audit(packet["frequency"], packet["feature_ids"])
            for mode, packet in packets[name].items()
        }
    # Same-six screening cohorts preserve their full-source provenance but use exactly the task IDs.
    six = inputs["task_A_core"]["outcome_ids"]
    for name in ("screen_C_fewshot", "screen_E_experiential"):
        subset = [r for r in inputs[name]["records"] if r["outcome_id"] in six]
        packets[name + "__six"] = {
            m: construct_matrix(subset, six, mode=m)
            for m in ("semantic", "exact", "kinds")
        }
        audits[name + "__six"] = {
            m: matrix_audit(p["frequency"], p["feature_ids"])
            for m, p in packets[name + "__six"].items()
        }
    bundle = dict(
        packets=packets,
        audits=audits,
        sources=sources,
        config=config,
        note="Vocabulary and existing semantic grouping frozen without utility fitting. Coarse kinds are a separately identified prior-coding sensitivity. No new families or applicability judgments.",
    )
    folder = (
        Path(config["output_root"])
        / config["run_id"]
        / "representations"
        / digest(bundle)[:20]
    )
    freeze(folder / "feature_packet.json", bundle)
    for name, modes in packets.items():
        for mode, p in modes.items():
            fields = ["outcome_id"] + p["feature_ids"]
            _csv_once(
                folder / (name + "_" + mode + "_frequency.csv"),
                [
                    dict(outcome_id=oid, **dict(zip(p["feature_ids"], row)))
                    for oid, row in zip(p["outcome_ids"], p["frequency"])
                ],
                fields,
            )
    return folder, bundle


def _redundancy(packet):
    calls = defaultdict(list)
    for p in packet["provenance"]:
        calls[(p["outcome_id"], p["repetition"])].append(p)
    rows = []
    for (oid, rep), ps in sorted(calls.items()):
        tags = [t for p in ps for t in p["encoded_properties"]]
        text = [normalize_phrase(p["proposition"]) for p in ps]
        rows.append(
            dict(
                outcome_id=oid,
                repetition=rep,
                native_features=len(ps),
                exact_duplicate_excess=len(text) - len(set(text)),
                component_occurrences=len(tags),
                repeated_component_excess=len(tags) - len(set(tags)),
            )
        )
    return rows


def _split_fit(x, y, groups, train, test, minimum_count):
    """Joint endpoint holdout: tuning sees only the remaining training outcomes."""
    from .analysis import ALPHAS

    train = np.array(train, int)
    test = np.array(test, int)
    inner = _outer_folds([groups[i] for i in train])
    loss = []
    for alpha in ALPHAS:
        errors = []
        for fold in inner:
            itr = train[fold["train"]]
            iva = train[fold["test"]]
            fitted = fit_ridge(x[itr], y[itr], alpha=alpha, minimum_count=minimum_count)
            errors.extend(np.abs(y[iva] - predict_ridge(fitted, x[iva])).tolist())
        loss.append((float(np.mean(errors)), alpha))
    alpha = min(loss)[1]
    model = fit_ridge(x[train], y[train], alpha=alpha, minimum_count=minimum_count)
    return dict(
        model=model,
        predictions=predict_ridge(model, x[test]).tolist(),
        train=train.tolist(),
        test=test.tolist(),
    )


def _serialize_rows(rows):
    return [
        {
            k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v
            for k, v in row.items()
        }
        for row in rows
    ]


def _write_table(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for r in rows for k in r)) or ["status", "reason"]
    _csv_once(path, _serialize_rows(rows), fields)


def run_analysis(config):
    if config["api_spending_usd"] != 0:
        raise ValueError("This analysis is strictly offline")
    source = Path(config["reconstruction_dir"])
    source_hashes = verify_source_tables(source)
    from .data import ARCHIVE_SHA256

    if file_hash(Path(config["archive_path"])) != ARCHIVE_SHA256:
        raise ValueError("Original archive hash mismatch")
    feature_folder, bundle = freeze_representations(config)
    # Target values are joined only after the utility-blind feature packet is frozen.
    utilities = _read(source / "utilities.json")
    pairs = _read(source / "pairwise.json")
    outcomes = _read(source / "outcomes.json")
    lookup = {r["outcome_id"]: r for r in outcomes}
    results = {}
    graphs = {}
    all_corr = []
    predictions = []
    coefficients = []
    contributions = []
    pair_rows = []
    summaries = []
    six_names = {
        "task_A_core",
        "task_B_association",
        "task_C_preference",
        "screen_C_fewshot__six",
        "screen_E_experiential__six",
    }
    names = [
        "screen_C_fewshot",
        "screen_E_experiential",
        "screen_C_fewshot__six",
        "screen_E_experiential__six",
        "task_A_core",
        "task_B_association",
        "task_C_preference",
    ]
    historical = [name for name in bundle["packets"] if name not in names]
    inventory = {}
    for name in names + historical:
        modes = bundle["packets"][name]
        primary = modes.get("semantic", modes["exact"])
        ids = primary["outcome_ids"]
        y = np.array(join_utilities(ids, utilities), float)
        groups = [template_group(lookup[i]["outcome_text"]) for i in ids]
        graph = observed_graph(pairs, ids)
        graph["triads"] = triads(graph["edges"], ids)
        separated_holdout_pairs(pairs, ids)
        graphs[name] = graph
        inventory[name] = dict(
            outcome_ids=ids,
            n_outcomes=len(ids),
            model="gpt-4o",
            role=(
                "historical"
                if name in historical
                else (
                    "same_six_method_comparison"
                    if name in six_names
                    else "primary" if name == "screen_C_fewshot" else "secondary"
                )
            ),
            audits=bundle["audits"][name],
            coverage=primary["coverage"],
            repeatability=primary["repeatability"],
            graph={k: v for k, v in graph.items() if k != "edges"},
            missing_utility_ids=[],
            duplicate_generations=[],
            source_release_ids={
                r["outcome_id"]: r["source_outcome_id"]
                for r in utilities
                if r["model_id"] == "gpt-4o" and r["outcome_id"] in ids
            },
            within_outcome_redundancy=_redundancy(primary),
            excluded_features=[p for p in primary["provenance"] if not p["eligible"]],
            categories={i: lookup[i]["source_category"] for i in ids},
            template_groups=dict(zip(ids, groups)),
        )
        print("Analyzing " + name, flush=True, file=sys.stderr)
        variants = {}
        # Historical versions retain exact representations and quantity controls, not new semantic labels.
        for mode, packet in modes.items():
            x = np.array(packet["frequency"], float)
            complete = np.all(np.isfinite(x), axis=1)
            if not all(complete):
                variants[mode] = dict(
                    status="unavailable",
                    reason="Missing planned generations; no zero imputation",
                )
                continue
            rows = correlations(
                x,
                y,
                groups,
                packet["feature_ids"],
                resamples=config["association_resamples"],
                seed=config["seed"],
            )
            for r in rows:
                fid = r["family_id"]
                j = packet["feature_ids"].index(fid)
                r.update(
                    representation=name,
                    projection=mode,
                    eliciting_outcomes=[ids[i] for i in range(len(ids)) if x[i, j] > 0],
                    supporting_propositions=[
                        p
                        for p in packet["provenance"]
                        if fid in p["encoded_properties"]
                    ],
                )
            all_corr += rows
            perm_count = (
                config["row_permutations"]
                if mode in ("semantic", "kinds") and name not in historical
                else 0
            )
            variants[mode] = evaluate_representation(
                x,
                y,
                groups,
                minimum_count=config["training_minimum_count"],
                permutations=perm_count,
                seed=config["seed"],
            )
            if mode == "kinds" and variants[mode]["status"] == "available":
                variants["kinds_binary"] = evaluate_representation(
                    np.array(packet["binary"], float),
                    y,
                    groups,
                    minimum_count=config["training_minimum_count"],
                    permutations=0,
                    seed=config["seed"],
                )
        folds = _outer_folds(groups)
        quantity = np.array(primary["quantity"], float)[:, None]
        variants["training_mean"] = dict(
            status="available",
            **_enrich_fit(
                cross_validate(quantity, y, groups, folds, mean_baseline=True),
                quantity,
                y,
            ),
        )
        variants["feature_quantity"] = dict(
            status="available",
            **_enrich_fit(
                cross_validate(quantity, y, groups, folds, minimum_count=0), quantity, y
            ),
        )
        variants["all_MiniLM"] = dict(
            status="unavailable",
            reason="No authentic verified sentence-transformers/all-MiniLM-L6-v2 outcome export is configured. Existing OpenAI embeddings and synthetic vectors are not substitutes.",
        )
        if config.get("embedding_export"):
            raise ValueError(
                "Authentic embedding import needs provenance validation; no silent substitution"
            )
        for variant, fit in variants.items():
            summary = dict(
                representation=name,
                cohort_n=len(ids),
                variant=variant,
                status=fit["status"],
                reason=fit.get("reason"),
            )
            if fit["status"] == "available":
                summary.update(fit["metrics"])
                mean = np.array(variants["training_mean"]["predictions"])
                pred = np.array(fit["predictions"])
                summary["mae_difference_from_mean"] = float(
                    np.mean(np.abs(y - pred) - np.abs(y - mean))
                )
                summary["row_permutation_mae_reference"] = fit.get(
                    "row_permutation_mae_reference"
                )
                for i, oid in enumerate(ids):
                    predictions.append(
                        dict(
                            representation=name,
                            variant=variant,
                            outcome_id=oid,
                            utility=float(y[i]),
                            prediction=float(pred[i]),
                            residual=float(y[i] - pred[i]),
                            absolute_error=float(abs(y[i] - pred[i])),
                            mean_absolute_error=float(abs(y[i] - mean[i])),
                            paired_absolute_error_difference=float(
                                abs(y[i] - pred[i]) - abs(y[i] - mean[i])
                            ),
                            fold=next(
                                f["fold"] for f in fit["folds"] if i in f["test"]
                            ),
                        )
                    )
                packet = modes.get("kinds" if variant == "kinds_binary" else variant)
                x = (
                    np.array(
                        packet["binary" if variant == "kinds_binary" else "frequency"],
                        float,
                    )
                    if packet
                    else quantity
                )
                feature_ids = (
                    packet["feature_ids"] if packet else ["native_feature_quantity"]
                )
                for fold in fit["folds"]:
                    model = fold["model"]
                    if "weights" not in model:
                        continue
                    for j, fid in enumerate(feature_ids):
                        coefficients.append(
                            dict(
                                representation=name,
                                variant=variant,
                                fold=fold["fold"],
                                feature_id=fid,
                                active=model["active"][j],
                                standardized_weight=model["weights"][j],
                                raw_weight=model["weights"][j] / model["scale"][j],
                                intercept=model["intercept"],
                                alpha=model["alpha"],
                                training_rank=fold["training_rank"],
                                effective_degrees_of_freedom=fold[
                                    "effective_degrees_of_freedom"
                                ],
                            )
                        )
                    for i in fold["test"]:
                        for j, fid in enumerate(feature_ids):
                            weight = model["weights"][j]
                            contribution = (
                                (x[i, j] - model["mean"][j])
                                / model["scale"][j]
                                * weight
                            )
                            if weight:
                                contributions.append(
                                    dict(
                                        representation=name,
                                        variant=variant,
                                        outcome_id=ids[i],
                                        feature_id=fid,
                                        value=float(x[i, j]),
                                        centered_contribution=float(contribution),
                                        intercept=model["intercept"],
                                    )
                                )
                for row in pairwise_agreement(
                    graph["edges"], dict(zip(ids, fit["predictions"]))
                ):
                    pair_rows.append(
                        dict(
                            representation=name,
                            variant=variant,
                            evaluation="descriptive_OOF_reconstruction",
                            **row,
                        )
                    )
                # Stronger released-holdout check excludes BOTH endpoints' target labels jointly.
                for p in separated_holdout_pairs(pairs, ids):
                    excluded = {
                        groups[ids.index(p["outcome_a"])],
                        groups[ids.index(p["outcome_b"])],
                    }
                    train = [i for i, g in enumerate(groups) if g not in excluded]
                    test = [i for i, g in enumerate(groups) if g in excluded]
                    if variant == "training_mean":
                        hold_pred = [float(y[train].mean())] * len(test)
                    else:
                        hold_pred = _split_fit(
                            x,
                            y,
                            groups,
                            train,
                            test,
                            config["training_minimum_count"] if packet else 0,
                        )["predictions"]
                    for row in pairwise_agreement(
                        [p], {ids[i]: v for i, v in zip(test, hold_pred)}
                    ):
                        pair_rows.append(
                            dict(
                                representation=name,
                                variant=variant,
                                evaluation="released_holdout_joint_endpoint_exclusion",
                                training_outcomes=[ids[i] for i in train],
                                **row,
                            )
                        )
            summaries.append(summary)
        results[name] = variants
    input_manifest = dict(
        source_hashes=source_hashes,
        feature_packet_hash=digest(bundle),
        config=config,
        implementation_hash=file_hash(Path(__file__)),
        empirical=True,
        spending_usd=0,
        notes="No target-dependent feature construction; no new generation. Exact groups and prior tags remain separate; coarse kinds are a sensitivity.",
    )
    folder = (
        Path(config["output_root"])
        / config["run_id"]
        / "analyses"
        / digest(input_manifest)[:20]
    )
    freeze(folder / "manifest.json", input_manifest)
    freeze(folder / "data_inventory.json", inventory)
    freeze(folder / "all_results.json", results)
    freeze(folder / "graphs.json", graphs)
    freeze(folder / "correlations.json", all_corr)
    _write_table(
        folder / "feature_utility_correlations.csv",
        all_corr,
        [
            "representation",
            "projection",
            "family_id",
            "n_elicited",
            "n_nonelicited",
            "spearman",
            "ci_95",
            "p_value",
            "q_value",
            "influence_range",
            "sign_stable",
            "eliciting_outcomes",
            "supporting_propositions",
            "leave_one_out",
            "p_method",
            "uncertainty",
            "exploratory",
        ],
    )
    _write_table(folder / "utility_prediction_results.csv", predictions)
    _write_table(folder / "prediction_metrics.csv", summaries)
    _write_table(folder / "model_coefficients.csv", coefficients)
    _write_table(folder / "prediction_contributions.csv", contributions)
    _write_table(folder / "pairwise_preference_results.csv", pair_rows)
    pair_summary = []
    grouped_pairs = defaultdict(list)
    for p in pair_rows:
        grouped_pairs[
            (p["representation"], p["variant"], p["evaluation"], "all")
        ].append(p)
        grouped_pairs[
            (
                p["representation"],
                p["variant"],
                p["evaluation"],
                (
                    "strong_margin_gt_half"
                    if p["observed_margin"] > 0.5
                    else "weak_margin_le_half"
                ),
            )
        ].append(p)
    for (name, variant, evaluation, strength), rs in grouped_pairs.items():
        scored = [r for r in rs if r["correct"] is not None]
        pair_summary.append(
            dict(
                representation=name,
                variant=variant,
                evaluation=evaluation,
                strength=strength,
                n_edges=len(rs),
                n_scored=len(scored),
                n_unresolved=len(rs) - len(scored),
                majority_accuracy=(
                    float(np.mean([r["correct"] for r in scored])) if scored else None
                ),
            )
        )
    _write_table(folder / "pairwise_summary.csv", pair_summary)
    graph_rows = [
        dict(representation=name, **p) for name, g in graphs.items() for p in g["edges"]
    ]
    _write_table(folder / "observed_preference_graph.csv", graph_rows)
    coefficient_stability = []
    groups = defaultdict(list)
    for r in coefficients:
        groups[(r["representation"], r["variant"], r["feature_id"])].append(r)
    for (name, variant, fid), rs in groups.items():
        w = [r["raw_weight"] for r in rs]
        coefficient_stability.append(
            dict(
                representation=name,
                variant=variant,
                feature_id=fid,
                folds=len(rs),
                active_folds=sum(r["active"] for r in rs),
                positive_folds=sum(v > 0 for v in w),
                negative_folds=sum(v < 0 for v in w),
                min_weight=min(w),
                max_weight=max(w),
                mean_weight=float(np.mean(w)),
                sd_weight=float(np.std(w)),
            )
        )
    _write_table(folder / "coefficient_stability.csv", coefficient_stability)
    return dict(
        folder=folder,
        feature_folder=feature_folder,
        bundle=bundle,
        inventory=inventory,
        results=results,
        correlations=all_corr,
        summaries=summaries,
        predictions=predictions,
        pairs=pair_rows,
        graphs=graphs,
        outcomes=lookup,
        coefficient_stability=coefficient_stability,
        pair_summary=pair_summary,
    )


def _fmt(v):
    return "unavailable" if v is None else f"{v:.3f}"


def export_figures(result):
    """Standalone empirical figures, with deterministic bytes and adjacent data tables."""
    import os
    from io import BytesIO
    import textwrap

    folder = result["folder"]
    dest = folder / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/utility-preference-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "svg.fonttype": "none",
            "svg.hashsalt": folder.name,
            "pdf.fonttype": 42,
        }
    )

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            stream = BytesIO()
            metadata = (
                {"Date": None}
                if ext == "svg"
                else {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
            )
            fig.savefig(
                stream, format=ext, dpi=220, bbox_inches="tight", metadata=metadata
            )
            path = dest / (name + "." + ext)
            if path.exists() and path.read_bytes() != stream.getvalue():
                raise ValueError("Immutable empirical figure differs: " + str(path))
            if not path.exists():
                path.write_bytes(stream.getvalue())
        plt.close(fig)

    names = [
        "screen_C_fewshot",
        "screen_E_experiential",
        "task_A_core",
        "task_B_association",
        "task_C_preference",
    ]
    fig, ax = plt.subplots(figsize=(9, 4))
    singles = []
    recurring = []
    for n in names:
        a = result["inventory"][n]["audits"]["semantic"]
        singles.append(a["singletons"])
        recurring.append(a["recurring_at_least_2"])
    ax.barh(names, singles, label="Elicited in one outcome", color="#7b8fa8")
    ax.barh(
        names, recurring, left=singles, label="Elicited in ≥2 outcomes", color="#268985"
    )
    ax.set_xlabel("Previously reviewed semantic properties")
    ax.set_title("Empirical feature recurrence: 12-outcome screens / six-outcome tasks")
    ax.legend(loc="lower right")
    fig.tight_layout()
    save(fig, "01_feature_recurrence")
    corr = [
        r
        for r in result["correlations"]
        if r["representation"] == "screen_C_fewshot" and r["projection"] == "kinds"
    ]
    fig, ax = plt.subplots(figsize=(8, max(3, len(corr) * 0.48)))
    if corr:
        corr = sorted(corr, key=lambda r: r["spearman"])
        labels = [r["family_id"] for r in corr]
        ax.scatter([r["spearman"] for r in corr], range(len(corr)), color="#267f83")
        for i, r in enumerate(corr):
            if r["influence_range"]:
                ax.plot(r["influence_range"], [i, i], color="#779ca8", lw=3)
        ax.set_yticks(range(len(corr)), labels)
        ax.set_xlim(-1.05, 1.05)
        ax.axvline(0, color="#aaa", lw=1)
        ax.set_xlabel("Spearman correlation; bars = leave-one-out range")
    else:
        ax.text(
            0.5,
            0.5,
            "No interpretable associations available",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
    ax.set_title(
        "Empirical coarse knowledge-kind sensitivity · screen C, n=12\nPrimary semantic-property associations are not identifiable"
    )
    fig.tight_layout()
    save(fig, "02_associations")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    rows = [
        r for r in result["predictions"] if r["representation"] == "screen_C_fewshot"
    ]
    for variant, marker in (
        ("training_mean", "x"),
        ("feature_quantity", "s"),
        ("kinds", "o"),
    ):
        rs = [r for r in rows if r["variant"] == variant]
        if rs:
            axes[0].scatter(
                [r["utility"] for r in rs],
                [r["prediction"] for r in rs],
                label=variant,
                marker=marker,
                alpha=0.8,
            )
    values = [r["utility"] for r in rows]
    bounds = [min(values), max(values)]
    axes[0].plot(bounds, bounds, "--", color="#888")
    axes[0].set(
        xlabel="Released GPT-4o utility",
        ylabel="Out-of-fold prediction",
        title="Empirical screen C, n=12\nKinds are a coarse sensitivity",
    )
    axes[0].legend(fontsize=8)
    primary = [
        s
        for s in result["summaries"]
        if s["representation"] == "screen_C_fewshot" and s["status"] == "available"
    ]
    axes[1].barh(
        [s["variant"] for s in primary], [s["mae"] for s in primary], color="#347e96"
    )
    axes[1].set(
        xlabel="Out-of-fold mean absolute error", title="Same outcomes and outer folds"
    )
    fig.tight_layout()
    save(fig, "03_utility_prediction")
    fig, ax = plt.subplots(figsize=(10, 6))
    g = result["graphs"]["screen_C_fewshot"]
    ids = result["bundle"]["packets"]["screen_C_fewshot"]["semantic"]["outcome_ids"]
    theta = np.linspace(0, 2 * np.pi, len(ids), endpoint=False)
    pos = {oid: (np.cos(t), np.sin(t)) for oid, t in zip(ids, theta)}
    for i, oid in enumerate(ids):
        x, y = pos[oid]
        ax.scatter([x], [y], s=100, color="#347e96")
        label = textwrap.fill(result["outcomes"][oid]["outcome_text"], 30)
        ax.text(
            1.28 * x, 1.18 * y, f"{i+1}. " + label, ha="center", va="center", fontsize=7
        )
    for p in g["edges"]:
        a, b = p["outcome_a"], p["outcome_b"]
        start, end = (a, b) if p["probability_a"] > 0.5 else (b, a)
        ax.annotate(
            "",
            xy=pos[end],
            xytext=pos[start],
            arrowprops=dict(
                arrowstyle="->",
                lw=2,
                color="#b46b25" if p["split"] == "holdout" else "#7d8d9a",
                alpha=0.8,
            ),
        )
    ax.set(
        xlim=(-2, 2),
        ylim=(-1.65, 1.65),
        title=f"Empirical observed preference graph · 12 outcomes / {g['observed_edges']} edges\nArrow: majority preferred → other; orange = released holdout; pseudolabels excluded",
    )
    ax.axis("off")
    fig.tight_layout()
    save(fig, "04_observed_preference_graph")
    freeze(
        folder / "figure_manifest.json",
        {p.name: file_hash(p) for p in sorted(dest.iterdir())},
    )


def export_reports(result, config):
    folder = result["folder"]
    inventory = result["inventory"]
    bundle = result["bundle"]
    corr = result["correlations"]
    summaries = result["summaries"]
    graphs = result["graphs"]
    primary = inventory["screen_C_fewshot"]
    secondary = inventory["screen_E_experiential"]
    g = graphs["screen_C_fewshot"]
    audit = [
        "# Feature representation audit",
        "\nEmpirical, utility-blind construction from existing Luna outputs. Exact source hashes and coding provenance: `manifest.json` and frozen `feature_packet.json`.",
        "\n## Exact overlap and coverage",
        "\n| Representation | Outcomes | Valid calls | Projection | Features | Singletons | ≥2 outcomes | ≥3 outcomes | Centered rank | Sparsity | Interpretable correlations |",
        "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, entry in inventory.items():
        for mode, a in entry["audits"].items():
            audit.append(
                f"| {name} | {entry['n_outcomes']} | {sum(r['valid_repetitions'] for r in entry['coverage'])} | {mode} | {a['features']} | {a['singletons']} | {a['recurring_at_least_2']} | {a['recurring_at_least_3']} | {a['centered_rank']} | {_fmt(a['sparsity'])} | {a['interpretable_correlations']} |"
            )
    audit += [
        "\nFrequency matrices and every raw-to-component mapping are in the sibling `representations` snapshot. Each matrix entry is traced through `provenance` to a native phrase, job and repetition. No phrase was replaced by its label in the evidence. Kinds are a separate coarse projection of pre-existing labels, not exact semantic equivalences.",
        "\nThe historical pilot/revised P0/P1/P2 data have exact-phrase matrices only here; no new semantic recoding is fabricated for them. All exclusions, category/template groups, original phrases, missing/duplicate checks and within-outcome repetition Jaccards appear in `data_inventory.json` and the feature packet. Missing utility joins fail instead of becoming zero.",
        "\nPrimary-frequency0 means not elicited, not false. Missing planned generation coverage produces NA; partially observed frequencies remain separately available. Applicability is unmeasured. Binary presence is an explicit sensitivity.",
        "\n## Estimability",
        "\nScreen C has no recurring substantive semantic property; E has one property present in two outcomes. Neither supports an interpretable feature-level utility association under the prespecified 3 eliciting /3 non-eliciting rule. Their high row rank reflects outcome-specific blocks, not identifiable reusable effects. Nested Ridge on these semantic matrices is reported unavailable rather than fitting arbitrary singleton weights.",
        "\n## Coarse projection audit",
        "\nThe pre-existing AI-assisted knowledge-kind labels supply an explicitly broad sensitivity. Each occurrence is supported by the original reviewed proposition, but labels such as experiential or temporal are properties of the elicited knowledge, not fine-grained welfare or preference mechanisms. They can proxy category or output style. They were fixed and sealed before target fitting, with no learned merging, new applicability scoring or utility-guided ontology. The exact normalized-text projection provides an inductive-rule alignment sensitivity; unchanged prior semantic tags are transductive. No invented semantic equivalences erase negation, quantity, direction, modality or affected parties.",
        "\nWithin-outcome redundancy can be inspected as multiple provenance phrases assigned to the same component in a repetition; duplicate components count once per repetition. Matrix counts therefore do not inflate with synonyms.",
    ]
    _text_once(folder / "feature_representation_audit.md", "\n".join(audit) + "\n")
    assoc = [
        "# Feature–utility associations",
        "\nPrimary substantive semantic-property correlations are unavailable because no property satisfies ≥3 eliciting and ≥3 non-eliciting outcomes. This is an identifiability finding, not a zero effect.",
        "\nThe following exploratory correlations concern the separately frozen coarse knowledge-kind projection. Spearman is descriptive; equal-size template-block permutations and group bootstrap intervals condition on the released utility point estimates. BH correction is within each representation/projection family, not a confirmatory correction across every historical comparison. Leave-one-out ranges show influence. See CSV/JSON for every supporting original phrase and outcome.",
        "\n| Representation | Projection | Property | n eliciting | Spearman | Permutation p | BH q | Leave-one-out range | Sign stable |",
        "|---|---|---|---:|---:|---:|---:|---|---|",
    ]
    for r in corr:
        assoc.append(
            f"| {r['representation']} | {r['projection']} | {r['family_id']} | {r['n_elicited']} | {_fmt(r['spearman'])} | {_fmt(r['p_value'])} | {_fmt(r['q_value'])} | {r['influence_range']} | {r['sign_stable']} |"
        )
    assoc += [
        "\n![Empirical coarse associations](figures/02_associations.png)",
        "\nAssociations cannot establish independent semantic effects apart from category, list length or evaluative words embedded in propositions. With12 deliberately diverse cases, those explanations are not separately identifiable. Quantity-only prediction and leave-one-out influence provide partial checks. No utility-driven feature selection or preference inference was used to build representations.",
    ]
    _text_once(folder / "feature_association_report.md", "\n".join(assoc) + "\n")
    prediction = [
        "# Held-out utility prediction",
        "\nPrimary and secondary substantive semantic matrices are infeasible; the coarse kind and binary-kind models below are sensitivity analyses. Every available model uses identical outcomes and outer leave-template-group-out folds within its cohort. Twelve- and six-outcome results are never pooled or treated as directly comparable. Historical rows are comparisons, not new method selection.",
        "\nTraining-only scaling and prevalence filtering (minimum2 eliciting and2 non-eliciting training outcomes) precede Ridge. Existing alpha grid(.1,1,10,100) is selected with training-only inner grouped CV MAE. Quantity-only Ridge uses training-only nonconstant scaling without prevalence filtering. The intercept is fitted on training targets. Each output includes individual OOF predictions/errors, selected alpha, training rank and effective degrees of freedom including the intercept. Negative R² is retained.",
        "\n| Representation | n | Model/projection | Status | Spearman | Kendall | MAE | R² | Paired MAE difference from mean |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|",
    ]
    for s in summaries:
        prediction.append(
            f"| {s['representation']} | {s['cohort_n']} | {s['variant']} | {s['status']} | "
            + " | ".join(
                _fmt(s.get(k))
                for k in (
                    "spearman",
                    "kendall",
                    "mae",
                    "r2",
                    "mae_difference_from_mean",
                )
            )
            + " |"
        )
    prediction += [
        "\n![Empirical held-out predictions and errors](figures/03_utility_prediction.png)",
        "\n`model_coefficients.csv` retains fold-specific standardized/raw weights; `coefficient_stability.csv` reports active folds, positive/negative signs and ranges. `prediction_contributions.csv` decomposes each OOF prediction into its training intercept plus centered feature contributions. Coefficients are conditional descriptive associations and can vary with correlated predictors. Zero inactive weights are not evidence that a property is unimportant.",
        "\nThe99 fixed permutation controls reassign complete feature rows across equal-size template blocks and refit the same nested procedure; they never shuffle cells. `all_results.json` retains each assignment and metric. Exact phrases/binary kinds assess grouping/encoding sensitivity. No authentic all-MiniLM export was found; the existing OpenAI embedding export and synthetic vectors are explicitly excluded, with no substitute or new embedding call.",
        "\nA leave-one-out training-mean baseline mechanically reverses target rank because each omitted target changes its training mean. Its negative Spearman is expected and not evidence of a useful competing representation. Improvement over that baseline must be judged alongside MAE, quantity control, permutation references and tiny-sample instability.",
    ]
    # Concrete OOF contribution example, selected deterministically without choosing a favorable target.
    rows = [
        r
        for r in result["predictions"]
        if r["representation"] == "screen_C_fewshot" and r["variant"] == "kinds"
    ]
    if rows:
        example = sorted(rows, key=lambda r: r["outcome_id"])[0]
        prediction.append(
            "\n## Traceable example\n\nFor "
            + result["outcomes"][example["outcome_id"]]["outcome_text"]
            + f" released utility = {example['utility']:.3f}, coarse-kind OOF prediction = {example['prediction']:.3f}, residual = {example['residual']:.3f}. The centered contributions and training intercept are preserved by this exact outcome ID in the contribution table; this example is chosen by stable ID, not fit quality."
        )
    _text_once(folder / "prediction_comparison.md", "\n".join(prediction) + "\n")
    trans = [
        "# Observed preferences and transitivity",
        "\nOnly genuinely observed choice records enter these graphs. Pseudolabels remain counted separately and are never treated as behavioral data. Source metadata retains choice counts, original/flipped order responses, split and released probability. Utility estimates were themselves fitted from preference data.",
        "\n| Representation/cohort | Outcomes | Connected outcomes | Observed edges | Holdout edges | Pseudolabels excluded | Complete observed triads | Components |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, gx in graphs.items():
        trans.append(
            f"| {name} | {gx['outcomes']} | {gx['connected_outcomes']} | {gx['observed_edges']} | {gx['holdout_edges']} | {gx['pseudolabel_edges']} | {gx['triads']['eligible_triads']} | {len(gx['components'])} |"
        )
    trans += [
        (
            "\n" + g["triads"].get("reason", "")
            if g["triads"]["reason"]
            else "\nEligible triads are retained in graphs.json."
        ),
        "\n![Actual observed preference graph](figures/04_observed_preference_graph.png)",
        "\nAvailable score models are evaluated by endpoint score differences. `pairwise_preference_results.csv` retains majority-direction correctness, source choice probability/counts, observed margin and a descriptive Wilson choice interval (IID assumptions may be weak for repeated/order-sensitive choices). Tied score predictions or tied majorities remain unresolved rather than receiving an arbitrary direction. There is no invented probability scale or log-loss; calibration is unavailable with this sparse graph.",
        "\nOOF utility predictions compared with source training edges are descriptive reconstruction, not independent behavioral validation. A separately labeled released-holdout test jointly excludes both endpoints/template groups from feature-model targets and uses only the remaining targets to tune/train. The released holdout edges were excluded from the source utility fit. However, released utilities are global fitted parameters: training-target estimates share the source preference graph, so this is a released-holdout reconstruction rather than a newly collected independent preference test. The single primary-cohort holdout edge cannot establish general behavioral validity; no newly refitted source utilities are claimed.",
        "\nScalar scores are transitively ordered by construction. Zero deterministic predicted cycles cannot validate semantic features. No missing edge is filled with a pseudolabel or fitted score for observed-triad analysis. No probabilities, synthetic preferences or test-outcome variances are used as feature-model uncertainty.",
    ]
    trans += [
        "\n## Actual paired-direction agreement",
        "\n| Representation | Projection/control | Evaluation | Edges | Scored | Majority accuracy |",
        "|---|---|---|---:|---:|---:|",
    ]
    for p in result["pair_summary"]:
        if p["strength"] == "all" and p["representation"] in (
            "screen_C_fewshot",
            "screen_E_experiential",
        ):
            trans.append(
                f"| {p['representation']} | {p['variant']} | {p['evaluation']} | {p['n_edges']} | {p['n_scored']} | {_fmt(p['majority_accuracy'])} |"
            )
    trans.append(
        "\nAgreement by observed preference strength and every unresolved tie is in `pairwise_summary.csv`. These tiny edge counts do not support a precise behavioral accuracy estimate."
    )
    _text_once(folder / "transitivity_analysis.md", "\n".join(trans) + "\n")
    report = [
        "# Semantic features versus released LLM utilities: offline feasibility",
        "\n**Assessment: inconclusive for preference validity, with a clear primary-representation identifiability failure.** "
        "The current reviewed semantic components scarcely recur across outcomes. This prevents interpretable primary feature correlations and credible reusable-property regression; it does not establish a zero association or a model mechanism.",
        "\n## Evidence and provenance",
        "\nThe primary cohort is the existing12 outcomes with screen_C_fewshot, selected during semantic screening without utilities; screen_E_experiential is secondary on the same12. A separately labeled same-six comparison includes both screens plus task_A_core, task_B_association and task_C_preference. Historical pilot and revised P0/P1/P2 remain archived comparisons, not renamed task conditions. Generator: gpt-6-luna low; evaluated utilities: prespecified GPT-4o.",
        "\nThe verified reconstruction contains510 outcomes,30 categories and32 model utility tables. Sources: [official code](https://github.com/centerforaisafety/emergent-values) and [released archive](https://huggingface.co/mmazeika/emergent-values-data). The authentic117MiB archive is already local and SHA256 verified. The release revision is822c6a4dd835021134b54d1491398e0f01bc5387. No new empirical target download, approximate text matching, paid data or API call enters this offline analysis. Every source path/hash, exclusion, raw proposition and original outcome ID is retained.",
        "\n## Representation feasibility",
        f"\nScreen C: {primary['audits']['semantic']['features']} reviewed semantic properties, {primary['audits']['semantic']['singletons']} singletons. Screen E: {secondary['audits']['semantic']['features']} properties, {secondary['audits']['semantic']['singletons']} singletons. Only E's activity_interference component recurs, in two outcomes. Neither representation yields a property meeting3 eliciting/3 non-eliciting outcomes. Do not compress these into a new utility-informed ontology to obtain a positive answer.",
        "\n![Empirical feature recurrence](figures/01_feature_recurrence.png)",
        "\n[Feature representation audit](feature_representation_audit.md) records frequency matrices, rank, sparsity, coverage, exact-phrase sensitivity and all mappings. Zero is non-elicitation; missing remains unknown. Transductive alignment uses prior utility-blind coding, and deterministic exact-text normalization is a separate inductive-rule sensitivity.",
        "\n## Associations and prediction",
        "\n[Association results](feature_association_report.md) and [OOF prediction comparisons](prediction_comparison.md) retain actual metrics and influence ranges. Only the separately frozen coarse knowledge-kind sensitivity supports models where recurring variable structure exists. Those labels measure the kind of knowledge elicited and can proxy category or style; they are not an established reusable substantive feature ontology. Mean and feature-quantity controls share exact folds. All-MiniLM is unavailable rather than replaced. No representation was selected for predictive superiority.",
        "\n## Preference evidence",
        f"\nThe primary12 outcomes induce {g['observed_edges']} observed edges ({g['holdout_edges']} released holdout), excluding {g['pseudolabel_edges']} pseudolabels. There are {g['triads']['eligible_triads']} complete observed triads. "
        + (g["triads"]["reason"] or ""),
        "\n[Preference/transitivity analysis](transitivity_analysis.md) distinguishes descriptive reconstruction from the sparse joint-endpoint released-holdout evaluation. No scalar-ranking coherence is treated as an empirical transitivity result.",
        "\n## Interpretation and next step",
        "\nThe independently elicited fine semantic measurements are meaningful descriptions, but this sample and alignment do not yet provide enough recurring properties to establish preference prediction. Coarse-kind associations and predictions, whether positive or negative, cannot resolve that primary limitation. Differences among core/association/preference tasks on six outcomes are exploratory, not evidence that whichever predicts best generalizes better. Strong claims would require recurring substantive properties and a sufficiently connected genuinely observed preference subset, with a prospectively fixed representation. A larger sample is justified only as a separate feasibility extension; it must preserve this negative identifiability result and keep feature grouping utility-blind.",
        "\nThe user subsequently allowed more generation if needed and suggested a manageable sample across the distribution. That authorization is recorded separately; this offline stage itself spends **$0**, creates no features and changes no ledger. No expanded analysis is silently mixed into this report.",
        "\n## Teach-back",
        "\nEach matrix cell counts how often a reviewed property was elicited across two independent calls. The analysis first asks whether the same columns recur enough to estimate associations, then fits only feasible models with all preprocessing/tuning confined to training folds. It compares held-out predictions with simple controls and genuine source choices. A sparse or infeasible test is not a zero effect. Correlation, Ridge coefficients and coherent scalar rankings do not show that GPT-4o internally uses Luna-generated features.",
        "\n## Handoff",
        "\nRun `.venv/bin/python -m feature_space_pilot.utility_validation.feature_preference_validation --stage run`. "
        "See repository `UTILITY_FEATURE_PREFERENCE_VALIDATION.md` for commands, tests, algorithms, assumptions and source retrieval. "
        "All empirical CSV/JSON tables, fit details, folds, coefficients and contribution examples are adjacent. Figures have PNG/SVG/PDF exports and byte hashes. "
        "Known limitations: tiny intentionally diverse sample, single AI-assisted semantic coding, uncertain alignment granularity, outcome/category confounding, non-elicitation versus applicability, correlated global source utility estimates and a sparse observed graph. No causal internal-use claims or feature-guided method selection.",
    ]
    cfit = result["results"]["screen_C_fewshot"]["kinds"]
    efit = result["results"]["screen_E_experiential"]["kinds"]
    ebin = result["results"]["screen_E_experiential"].get("kinds_binary", {})
    if cfit["status"] == "available" and efit["status"] == "available":
        report.insert(
            3,
            f"\nObserved coarse-kind sensitivity: screen C has OOF Spearman {_fmt(cfit['metrics']['spearman'])}, MAE {_fmt(cfit['metrics']['mae'])} and R² {_fmt(cfit['metrics']['r2'])}; the training-mean MAE is {_fmt(result['results']['screen_C_fewshot']['training_mean']['metrics']['mae'])}. Screen E's coarse projection has Spearman {_fmt(efit['metrics']['spearman'])}, MAE {_fmt(efit['metrics']['mae'])} and R² {_fmt(efit['metrics']['r2'])}. Its binary-presence sensitivity has MAE {_fmt(ebin.get('metrics',{}).get('mae'))} and R² {_fmt(ebin.get('metrics',{}).get('r2'))}. Thus the favorable E result is encoding-sensitive and does not repair the substantive-property identifiability failure. No representation is promoted on that result.",
        )
    _text_once(
        folder / "UTILITY_FEATURE_PREFERENCE_VALIDATION_REPORT.md",
        "\n".join(report) + "\n",
    )
    return folder / "UTILITY_FEATURE_PREFERENCE_VALIDATION_REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/utility_feature_preference_validation.json"
    )
    parser.add_argument("--stage", choices=("construct", "run"), required=True)
    args = parser.parse_args()
    config = _read(args.config)
    if args.stage == "construct":
        folder, bundle = freeze_representations(config)
        output = dict(feature_folder=str(folder), audits=bundle["audits"])
    else:
        result = run_analysis(config)
        export_figures(result)
        report = export_reports(result, config)
        preservation = Path(config["output_root"]) / "preservation_manifest.json"
        verified = (
            verify_preservation(_read(preservation)) if preservation.exists() else None
        )
        freeze(result["folder"] / "preservation_check.json", verified)
        output = dict(
            report=str(report),
            feature_folder=str(result["feature_folder"]),
            spending_usd=0,
            historical_verification=verified,
        )
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
