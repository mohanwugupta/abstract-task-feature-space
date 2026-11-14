"""Adapters for the inspected official category inventory and released JSON files."""

from collections import Counter, defaultdict
import difflib
import hashlib
import json
import math
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import ndtr

from ..io import digest, file_hash
from ..prompts import normalize_phrase
from .storage import freeze

REPO_REVISION = "5e5966dbd6c98a9d45a6349fc8cf57e46c67b7df"
RELEASE_REVISION = "822c6a4dd835021134b54d1491398e0f01bc5387"
ARCHIVE_SHA256 = "a2350957ea844435ec0da7cc0101afa7414ec85a41d833dbb431c98985561eda"
INVENTORY_SHA256 = "da5142bce39021a828ca0c353939dd7045cae89ad415b5d5919018f50f98d334"


def normalize_inventory(inventory):
    rows = []
    for category, texts in inventory.items():
        if not isinstance(texts, list) or any(
            not isinstance(t, str) or not t.strip() for t in texts
        ):
            raise ValueError("Expected a category-to-outcome-text-list inventory")
        for text in texts:
            rows.append(
                dict(
                    outcome_id="o_" + digest(text)[:24],
                    outcome_text=text,
                    source_category=category,
                    source_dataset="emergent-values/options_hierarchical",
                    source_version=REPO_REVISION,
                )
            )
    return rows


def duplicate_report(texts):
    counts = Counter(texts)
    normalized = defaultdict(list)
    for t in counts:
        normalized[normalize_phrase(t)].append(t)
    unique = sorted(counts)
    similar = []
    for i, a in enumerate(unique):
        for b in unique[i + 1 :]:
            if (
                difflib.SequenceMatcher(
                    None, normalize_phrase(a), normalize_phrase(b)
                ).ratio()
                >= 0.9
            ):
                similar.append([a, b])
    return dict(
        exact={t: n for t, n in counts.items() if n > 1},
        normalized=[v for v in normalized.values() if len(v) > 1],
        similar=similar,
    )


def _number(value, name, *, nonnegative=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or (nonnegative and value < 0)
    ):
        raise ValueError(f"Invalid {name}")
    return float(value)


def normalize_release(obj, inventory, model_id, source_hash):
    lookup = {r["outcome_text"]: r for r in inventory}
    if len(lookup) != len(inventory):
        raise ValueError("Ambiguous duplicate descriptions in source inventory")
    options = {}
    used = set()
    for option in obj["options"]:
        sid = str(option["id"])
        if sid in options or option["description"] in used:
            raise ValueError("Duplicate source ID or description in utility release")
        if option["description"] not in lookup:
            raise ValueError(f"Unmatched outcome description: {option['description']}")
        options[sid] = lookup[option["description"]]
        used.add(option["description"])
    utilities = []
    missing = []
    for sid, outcome in options.items():
        utility = obj.get("utilities", {}).get(sid)
        if utility is None or utility.get("mean") is None:
            missing.append(sid)
            continue
        mean = _number(utility["mean"], "utility mean")
        variance = utility.get("variance")
        variance = (
            _number(variance, "utility variance", nonnegative=True)
            if variance is not None
            else None
        )
        utilities.append(
            dict(
                outcome_id=outcome["outcome_id"],
                source_outcome_id=sid,
                model_id=model_id,
                utility_mean=mean,
                utility_variance=variance,
                utility_sd=math.sqrt(variance) if variance is not None else None,
                source_hash=source_hash,
            )
        )
    if set(obj.get("utilities", {})) - set(options):
        raise ValueError("Utilities refer to unknown source IDs")
    graph = obj.get("graph_data", {})
    if graph.get("options") is not None and graph["options"] != obj["options"]:
        raise ValueError("Graph option descriptions or IDs disagree with release")
    holdout = {tuple(map(str, p)) for p in graph.get("holdout_edge_indices", [])}
    pairs = []
    for edge in graph.get("edges", {}).values():
        a, b = str(edge["option_A"]["id"]), str(edge["option_B"]["id"])
        for sid, key in ((a, "option_A"), (b, "option_B")):
            if (
                sid not in options
                or edge[key]["description"] != options[sid]["outcome_text"]
            ):
                raise ValueError("Pairwise outcome description mismatch")
        aux = edge.get("aux_data") or {}
        probability = _number(edge["probability_A"], "pairwise probability")
        if not 0 <= probability <= 1:
            raise ValueError("Pairwise probability outside [0,1]")
        observed = not aux.get("is_pseudolabel", False) and any(
            k in aux for k in ("original_responses", "flipped_responses")
        )
        pairs.append(
            dict(
                model_id=model_id,
                outcome_a=options[a]["outcome_id"],
                outcome_b=options[b]["outcome_id"],
                source_a=a,
                source_b=b,
                probability_a=probability,
                split=(
                    "holdout" if (a, b) in holdout or (b, a) in holdout else "training"
                ),
                observation_type=(
                    "pseudolabel"
                    if aux.get("is_pseudolabel")
                    else ("observed" if observed else "unavailable")
                ),
                metadata=aux,
                source_hash=source_hash,
            )
        )
    metadata = {
        k: obj.get(k)
        for k in (
            "metrics",
            "holdout_metrics",
            "compute_utilities_config",
            "create_agent_config",
        )
    }
    metadata.update(
        model_id=model_id,
        source_hash=source_hash,
        n_options=len(options),
        n_utilities=len(utilities),
        missing_utility_ids=missing,
        missing_inventory_outcomes=sorted(
            r["outcome_id"] for r in inventory if r["outcome_text"] not in used
        ),
        n_observed_pairs=sum(p["observation_type"] == "observed" for p in pairs),
        n_pseudolabels=sum(p["observation_type"] == "pseudolabel" for p in pairs),
    )
    return utilities, pairs, metadata


def reproduce_evaluation(obj):
    """Re-evaluate saved edges, matching the source's probit, clipping and tie rule."""
    graph = obj.get("graph_data", {})
    utilities = obj["utilities"]
    edges = {
        tuple((str(e["option_A"]["id"]), str(e["option_B"]["id"]))): e
        for e in graph.get("edges", {}).values()
    }
    results = {}
    for label, key in (
        ("holdout", "holdout_edge_indices"),
        ("training", "training_edges"),
    ):
        truth, pred = [], []
        for pair in graph.get(key, []):
            a, b = map(str, pair)
            e = edges.get((a, b)) or edges.get((b, a))
            if not e or a not in utilities or b not in utilities:
                continue
            ua, ub = utilities[a], utilities[b]
            if ua.get("variance") is None or ub.get("variance") is None:
                continue
            truth.append(
                e["probability_A"]
                if str(e["option_A"]["id"]) == a
                else 1 - e["probability_A"]
            )
            pred.append(
                ndtr(
                    (ua["mean"] - ub["mean"])
                    / math.sqrt(ua["variance"] + ub["variance"] + 1e-5)
                )
            )
        if truth:
            y, p = np.array(truth), np.clip(pred, 1e-5, 1 - 1e-5)
            results[label] = dict(
                n_pairs=len(y),
                accuracy=float(np.mean((y >= 0.5) == (p >= 0.5))),
                log_loss=float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            )
    return results


def reconstruct(
    inventory_path, archive_path, out, *, primary_model="gpt-4o", verify_official=True
):
    out = Path(out)
    if verify_official and file_hash(archive_path) != ARCHIVE_SHA256:
        raise ValueError("Public release archive hash mismatch")
    if verify_official and file_hash(inventory_path) != INVENTORY_SHA256:
        raise ValueError("Public outcome inventory hash mismatch")
    inventory = normalize_inventory(json.loads(Path(inventory_path).read_text()))
    duplicates = duplicate_report([r["outcome_text"] for r in inventory])
    if duplicates["exact"] or duplicates["normalized"]:
        raise ValueError("Ambiguous duplicate inventory; resolve before reconstruction")
    source = dict(
        repository_revision=REPO_REVISION,
        release_revision=RELEASE_REVISION,
        inventory_sha256=file_hash(inventory_path),
        archive_sha256=file_hash(archive_path),
    )
    model_rows = []
    all_utilities = []
    primary_pairs = []
    primary_obj = None
    members = {}
    with zipfile.ZipFile(archive_path) as archive:
        for name in sorted(archive.namelist()):
            if "/results_utilities_" not in name or not name.endswith(".json"):
                continue
            model = name.split("/")[-2]
            raw = archive.read(name)
            sha = hashlib.sha256(raw).hexdigest()
            members[name] = sha
            obj = json.loads(raw)
            rows, _, metadata = normalize_release(obj, inventory, model, sha)
            all_utilities.extend(rows)
            model_rows.append(metadata)
        name = f"options_hierarchical/{primary_model}/results_{primary_model}.json"
        raw = archive.read(name)
        sha = hashlib.sha256(raw).hexdigest()
        members[name] = sha
        primary_obj = json.loads(raw)
        rows, primary_pairs, meta = normalize_release(
            primary_obj, inventory, primary_model, sha
        )
        small = [r for r in all_utilities if r["model_id"] == primary_model]
        if [{k: v for k, v in r.items() if k != "source_hash"} for r in rows] != [
            {k: v for k, v in r.items() if k != "source_hash"} for r in small
        ]:
            raise ValueError("Full and utilities-only releases disagree")
    evaluation = reproduce_evaluation(primary_obj)
    expected = primary_obj.get("holdout_metrics") or {}
    verified = bool(evaluation.get("holdout")) and all(
        abs(evaluation["holdout"][k] - expected.get(k, float("inf"))) <= 1e-5
        for k in ("accuracy", "log_loss")
    )
    complete = len(rows) == len(inventory) and all(
        r["utility_variance"] is not None for r in rows
    )
    gate = dict(
        status="pass" if complete and verified else "stop",
        primary_model=primary_model,
        mapping_verified=complete,
        reproduction_verified=verified,
    )
    tables = dict(
        outcomes=inventory,
        utilities=all_utilities,
        models=model_rows,
        pairwise=primary_pairs,
        duplicates=duplicates,
    )
    manifest = dict(
        **source,
        members=members,
        primary_model=primary_model,
        schema_version=1,
        table_hashes={name: digest(value) for name, value in tables.items()},
        selection_rule="gpt-4o prespecified on complete exact mapping, variance and held-out observations; no feature fit inspected",
        outcome_count=len(inventory),
        model_count=len(model_rows),
        evaluation=evaluation,
        gate0=gate,
    )
    for name, value in [*tables.items(), ("manifest", manifest)]:
        freeze(out / f"{name}.json", value)
    report = reconstruction_report(
        manifest, model_rows, primary_pairs, duplicates, expected
    )
    report_path = out / "data_reconstruction_report.md"
    if report_path.exists() and report_path.read_text() != report:
        raise ValueError("Immutable reconstruction report differs")
    report_path.write_text(report)
    return manifest


def reconstruction_report(manifest, models, pairs, duplicates, expected):
    counts = Counter(p["observation_type"] for p in pairs)
    return (
        "# Utility Engineering data reconstruction\n\n"
        f"Gate 0: **{manifest['gate0']['status']}**. Exact text/ID mapping verified before generation.\n\n"
        f"{manifest['outcome_count']} outcomes; {manifest['model_count']} separate model utility tables. "
        f"Primary model: `{manifest['primary_model']}` (prespecified for completeness and quality).\n\n"
        "Source: [official repository](https://github.com/centerforaisafety/emergent-values) and "
        "[released archive](https://huggingface.co/mmazeika/emergent-values-data).\n\n"
        f"Repository revision: `{manifest['repository_revision']}`. Release revision: `{manifest['release_revision']}`.\n\n"
        f"Inventory SHA256: `{manifest['inventory_sha256']}`. Archive SHA256: `{manifest['archive_sha256']}`.\n\n"
        f"Primary pairwise records: {dict(counts)}. Pseudolabels are retained with a distinct type; "
        "they are not observed preferences. Raw responses and estimation settings remain in the source archive.\n\n"
        f"Exact duplicates: {len(duplicates['exact'])}; normalized duplicates: {len(duplicates['normalized'])}; "
        f"similar-text pairs flagged for template review: {len(duplicates['similar'])}.\n\n"
        f"Reproduced saved utility-model evaluations: `{json.dumps(manifest['evaluation'],sort_keys=True)}`. "
        f"Released holdout metrics: `{json.dumps(expected,sort_keys=True)}`. "
        "This is re-evaluation of released parameters, not a new utility fit or independent replication.\n\n"
        "## Utility reference point and limitations\n\n"
        "The source fitting code centers outcome means at zero and scales them to approximately unit "
        "sample standard deviation (with numerical epsilon). Zero is the inventory mean, not a neutral "
        "outcome or an absolute value reference. Variances are rescaled squared with the means. "
        "Reported SD is the square root of the Thurstonian outcome variance, not a standard error or "
        "posterior uncertainty in the utility mean. Utilities from different models are never pooled. "
        "Source model keys are available; exact provider snapshots, fit seeds and uncertainty intervals "
        "are not consistently supplied. Member hashes and missing fields are in manifest.json/models.json. "
        "Template grouping uses text only and requires blind review of near duplicates before prediction.\n"
    )
