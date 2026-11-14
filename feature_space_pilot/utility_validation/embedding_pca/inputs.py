"""The semantic stages receive only a white-listed, utility-free native inventory."""

from collections import Counter
import json
from pathlib import Path

from ...io import digest, file_hash
from ..storage import freeze


def read(path):
    return json.loads(Path(path).read_text())


def inventory_from_records(records, outcomes, *, expected=(60, 120, 944)):
    allowed = {
        "job_id",
        "outcome_id",
        "repetition",
        "features",
        "usage",
        "prompt_family",
        "generator",
        "prompt_version",
        "input_hash",
        "raw_path",
    }
    if any(not set(r) <= allowed for r in records):
        raise ValueError("Unknown record fields; utility targets are prohibited")
    lookup = {r["outcome_id"]: r for r in outcomes}
    if len(lookup) != len(outcomes):
        raise ValueError("Duplicate outcome identity")
    if len({r["job_id"] for r in records}) != len(records):
        raise ValueError("Duplicate generation job")
    if len({(r["outcome_id"], r["repetition"]) for r in records}) != len(records):
        raise ValueError("Duplicate outcome repetition")
    if any(
        r["outcome_id"] not in lookup or r["repetition"] not in (1, 2) for r in records
    ):
        raise ValueError("Unknown source outcome or repetition")
    if any(
        {r["repetition"] for r in records if r["outcome_id"] == oid} != {1, 2}
        for oid in lookup
    ):
        raise ValueError("Missing native generation")
    if (len(outcomes), len(records), sum(len(r["features"]) for r in records)) != tuple(
        expected
    ):
        raise ValueError("Exact outcome/call/proposition totals required")
    features = []
    repeated = []
    for r in records:
        if not r["usage"].get("response_id"):
            raise ValueError("Missing source response identity")
        oid = r["outcome_id"]
        o = lookup[oid]
        for text, n in Counter(r["features"]).items():
            if n > 1:
                repeated.append(
                    dict(job_id=r["job_id"], proposition=text, native_occurrences=n)
                )
        for index, text in enumerate(r["features"]):
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Invalid native proposition")
            features.append(
                dict(
                    row_id="sentence_" + digest([r["job_id"], index])[:24],
                    outcome_id=oid,
                    source_outcome_id=str(o["source_outcome_id"]),
                    outcome_text=o["outcome_text"],
                    source_category=o["source_category"],
                    repetition=r["repetition"],
                    within_list_index=index,
                    proposition=text,
                    job_id=r["job_id"],
                    source_response_id=r["usage"]["response_id"],
                    source_raw_path=r.get("raw_path"),
                )
            )
    clean = [
        {
            k: r[k]
            for k in (
                "outcome_id",
                "outcome_text",
                "source_category",
                "source_outcome_id",
            )
        }
        for r in outcomes
    ]
    return dict(
        outcomes=clean,
        features=features,
        within_native_list_repeats=repeated,
        repetition_weighting="Every native sentence occurrence is one PCA observation. Outcome pooling weights its sentences equally; repetitions with more sentences contribute more. Original same-text occurrences are preserved; duplicate exporter jobs are rejected.",
        empirical=True,
        utility_targets_present=False,
    )


def root(config):
    return Path(config["output_root"]) / config["run_id"]


def audit(config):
    source = Path(config["source_root"])
    previous = Path(config["previous_analysis"])
    old_manifest = read(previous / "manifest.json")
    # Byte hashes validate target files without parsing any target values.
    hashes = dict(old_manifest["source_hashes"])
    for p, h in hashes.items():
        if file_hash(Path(p)) != h:
            raise ValueError("Frozen empirical source changed: " + p)
    exported = read(source / "generated_features.json")
    crosswalk = read(source / "source_id_crosswalk.json")["rows"]
    from ..generation import completed

    verified = {
        r["job_id"]: r
        for directory in {Path(r["raw_path"]).parent.parent for r in exported}
        for r in completed(directory)
    }
    if any(verified.get(r["job_id"]) != r for r in exported):
        raise ValueError("Exporter differs from original provider output")
    inventory = inventory_from_records(exported, crosswalk)
    counts = Counter(r["source_category"] for r in inventory["outcomes"])
    if len(counts) != 30 or set(counts.values()) != {2}:
        raise ValueError("Frozen whole-source-category cohort changed")
    for filename in (
        "generated_features.json",
        "sample_manifest.json",
        "source_id_crosswalk.json",
        "protocol.json",
    ):
        hashes[str(source / filename)] = file_hash(source / filename)
    hashes["PRD_Feature_Embedding_PCA_Utility_Validation.md"] = file_hash(
        Path("PRD_Feature_Embedding_PCA_Utility_Validation.md")
    )
    ledgers = {
        str(p): file_hash(p)
        for p in Path("artifacts").rglob("*budget*.jsonl")
        if p.is_file()
    }
    out = root(config)
    freeze(out / "config.json", config)
    freeze(out / "feature_inventory.json", inventory)
    manifest = dict(
        source_hashes=hashes,
        ledger_hashes=ledgers,
        inventory_hash=digest(inventory),
        config_hash=digest(config),
        n_outcomes=60,
        n_calls=120,
        n_native_propositions=944,
        api_calls=0,
        paid_cost_usd=0,
        target_stratified_sample=True,
        prior_family_rules_used=False,
    )
    freeze(out / "input_audit.json", manifest)
    return manifest


def load_inventory(config):
    out = root(config)
    inventory = read(out / "feature_inventory.json")
    manifest = read(out / "input_audit.json")
    if digest(inventory) != manifest["inventory_hash"]:
        raise ValueError("Utility-free inventory hash mismatch")
    if digest(config) != manifest["config_hash"]:
        raise ValueError("Frozen analysis configuration changed")
    return inventory


def verify_preserved(config):
    manifest = read(root(config) / "input_audit.json")
    for p, h in {**manifest["source_hashes"], **manifest["ledger_hashes"]}.items():
        if file_hash(Path(p)) != h:
            raise ValueError("Original input or budget ledger changed: " + p)
    return dict(
        source_files=len(manifest["source_hashes"]),
        ledgers=len(manifest["ledger_hashes"]),
        unchanged=True,
        paid_api_calls=0,
    )
