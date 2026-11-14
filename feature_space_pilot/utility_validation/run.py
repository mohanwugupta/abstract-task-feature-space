"""Explicit gated CLI. Offline stages never construct an API client or read keys."""

import argparse
import csv
import json
from pathlib import Path
import sys
import urllib.request

from ..io import canonical, digest, file_hash, write_csv
from ..prompts import normalize_phrase
from .audit import evaluate_review, review_table, review_html, LABELS
from .data import ARCHIVE_SHA256, REPO_REVISION, RELEASE_REVISION, reconstruct
from .generation import jobs, completed, preflight, execute
from .prompts import prompt
from .sampling import select_outcomes
from .storage import freeze


def _read(path):
    return json.loads(Path(path).read_text())


def download_sources(config):
    """Only called on explicit --download-sources; no paid endpoints."""
    from ..io import file_hash

    targets = [
        (
            Path(config["inventory_path"]),
            f"https://raw.githubusercontent.com/centerforaisafety/emergent-values/{REPO_REVISION}/utility_analysis/shared_options/options_hierarchical.json",
        ),
        (
            Path(config["archive_path"]),
            f"https://huggingface.co/mmazeika/emergent-values-data/resolve/{RELEASE_REVISION}/options_hierarchical.zip",
        ),
    ]
    for path, url in targets:
        if path.exists():
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".download")
        urllib.request.urlretrieve(url, temporary)
        if path.suffix == ".zip" and file_hash(temporary) != ARCHIVE_SHA256:
            raise ValueError("Downloaded release hash mismatch")
        temporary.replace(path)


def prepare(config):
    source = Path(config["reconstruction_dir"])
    manifest = _read(source / "manifest.json")
    if manifest.get("gate0", {}).get("status") != "pass":
        raise ValueError("Gate 0 must verify the outcome-to-utility mapping")
    outcomes = _read(source / "outcomes.json")
    if manifest.get("table_hashes", {}).get("outcomes", digest(outcomes)) != digest(
        outcomes
    ):
        raise ValueError("Normalized outcome table hash mismatch")
    sample = select_outcomes(outcomes, seed=config["seed"])
    run_id = config.get("run_id", "pilot_v1")
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be one path component")
    directory = Path(config["output_root"]) / run_id
    revision = config.get("revision")
    parent = None
    if revision:
        parent_id = revision.get("parent_run", "")
        if (
            not parent_id
            or Path(parent_id).name != parent_id
            or parent_id in {".", "..", run_id}
        ):
            raise ValueError("A prompt revision requires a separate parent run")
        parent = Path(config["output_root"]) / parent_id
        previous = _read(parent / "protocol.json")
        parent_gate = parent / "gate1.json"
        audited_failure = (
            parent_gate.exists()
            and _read(parent_gate).get("status") == "revise_or_stop"
        )
        authorization = revision.get("authorization") or {}
        user_directed = (
            authorization.get("kind") == "user_directed_prompt_revision"
            and revision.get("reviewer") == "user"
            and bool(authorization.get("instruction"))
        )
        if (
            previous.get("revision")
            or not (audited_failure or user_directed)
            or previous["sample_hash"] != digest(sample)
            or previous["generator"] != config["generator"]
        ):
            raise ValueError(
                "Only one revision after a failed blind audit or explicit user direction is permitted; retain sample and generator"
            )
    protocol = dict(
        source_manifest_hash=digest(manifest),
        generator=config["generator"],
        sample_hash=digest(sample),
        attempts=config.get("attempts", 2),
        prompt_templates={
            p: prompt(outcomes[0], p, revision=revision)["template_hash"]
            for p in ("P0", "P1", "P2")
        },
        repetitions=2,
        feature_cap=8,
        primary_model=manifest["primary_model"],
        embedding_model_id=config.get(
            "embedding_model_id", "sentence-transformers/all-MiniLM-L6-v2"
        ),
    )
    if revision:
        protocol["revision"] = revision
    if config.get("comparison"):
        if not revision:
            raise ValueError("A comparison protocol requires the single revised pilot")
        if (
            config["comparison"].get("baseline_run", revision["parent_run"])
            != revision["parent_run"]
        ):
            raise ValueError("The comparison baseline must be the preserved parent run")
        protocol["comparison"] = config["comparison"]
        freeze(
            Path(config["output_root"]) / "revision_policy.json",
            dict(
                baseline_run=revision["parent_run"],
                expansion_run=run_id,
                requirement="Pass blinded useful-feature comparison before 60-outcome expansion",
                comparison=config["comparison"],
            ),
        )
    freeze(directory / "protocol.json", protocol)
    freeze(directory / "sample.json", sample)
    if parent:
        eligible = {
            j["job_id"]
            for j in jobs(
                [r for r in outcomes if r["outcome_id"] in sample["expanded"]],
                config["generator"],
                revision=revision,
            )
        }
        # Reuse identical completed inputs from the original run. Changed prompts
        # have different hashes; their old receipts remain solely in the parent.
        for path in sorted((parent / "raw").glob("*.json")):
            receipt = _read(path)
            if receipt["job"]["job_id"] in eligible:
                freeze(directory / "raw" / path.name, receipt)
    # Deliberately export only text/category/group data, never utilities.
    selected = [
        dict(
            r,
            selection="pilot" if r["outcome_id"] in sample["pilot"] else "expansion",
            template_group=sample["groups"][r["outcome_id"]],
        )
        for r in outcomes
        if r["outcome_id"] in sample["expanded"]
    ]
    write_csv(directory / "blind_sample.csv", selected, list(selected[0]))
    return directory


def _selection(config, directory, expanded):
    sample = _read(directory / "sample.json")
    lookup = {
        r["outcome_id"]: r
        for r in _read(Path(config["reconstruction_dir"]) / "outcomes.json")
    }
    ids = sample["expanded" if expanded else "pilot"]
    return [lookup[i] for i in ids]


def _plan(config, directory, expanded):
    return jobs(
        _selection(config, directory, expanded),
        config["generator"],
        revision=config.get("revision"),
    )


def _gate1(directory):
    screening_policy = directory.parent / "screening_policy.json"
    if screening_policy.exists():
        policy = _read(screening_policy)
        method = directory.parent / policy["run_id"] / "frozen_method.json"
        protocol = _read(directory / "protocol.json")
        if not method.exists() or protocol.get("screening_method_hash") != digest(
            _read(method)
        ):
            raise ValueError(
                "Current candidate screen supersedes historical prompt gates; the 60-outcome study must use the newly frozen measurement method"
            )
    policy = directory.parent / "revision_policy.json"
    if policy.exists() and _read(policy)["expansion_run"] != directory.name:
        raise ValueError(
            "Original pilot is a preserved baseline; expansion requires the revised comparison"
        )
    protocol = _read(directory / "protocol.json")
    if protocol.get("comparison"):
        comparison_gate = directory / "comparison_gate.json"
        if (
            not comparison_gate.exists()
            or _read(comparison_gate).get("status") != "pass"
        ):
            raise ValueError(
                "Blinded useful-feature comparison must pass before expansion"
            )
    path = directory / "gate1.json"
    if not path.exists() or _read(path).get("status") != "pass":
        raise ValueError(
            "Gate 1 requires a completed blind proposition review before expansion"
        )
    return _read(path)


def _complete_records(config, directory, expanded):
    plan = _plan(config, directory, expanded)
    done = {r["job_id"]: r for r in completed(directory)}
    missing = [j["job_id"] for j in plan if j["job_id"] not in done]
    if missing:
        raise ValueError(
            f"All {len(plan)} generation outputs are required; {len(missing)} remain incomplete"
        )
    return [done[j["job_id"]] for j in plan]


def analyze_pilot(config, directory, *, review_csv=None, review_decisions=None):
    records = _complete_records(config, directory, False)
    outcomes = _selection(config, directory, False)
    table = review_table(records, outcomes)
    freeze(directory / "pilot_features.json", records)
    review_directory = (
        directory
        / "pilot_reviews"
        / digest(
            dict(
                selection=table,
                implementation={
                    name: file_hash(Path(__file__).with_name(name))
                    for name in ("audit.py", "figures.py")
                },
            )
        )[:20]
    )
    freeze(review_directory / "review_selection.json", table)
    export = review_directory / "review_blank.csv"
    write_csv(export, table, list(table[0]) if table else ["review_id"])
    packet = review_html(table, records, outcomes)
    html_path = review_directory / "blind_review.html"
    if html_path.exists() and html_path.read_text() != packet:
        raise ValueError("Immutable blind review packet differs")
    if not html_path.exists():
        html_path.write_text(packet)
    from .figures import render_figures

    render_figures(
        review_directory,
        dict(synthetic=False, gate1=dict(status="pending")),
        records,
        outcomes,
        {},
        prompt_only=True,
    )
    features = [
        dict(
            outcome_id=r["outcome_id"],
            prompt_family=r["prompt_family"],
            repetition=r["repetition"],
            job_id=r["job_id"],
            proposition=phrase,
        )
        for r in records
        for phrase in r["features"]
    ]
    write_csv(
        directory / "pilot_feature_table.csv",
        features,
        ["outcome_id", "prompt_family", "repetition", "job_id", "proposition"],
    )
    if review_csv is None:
        return dict(
            status="awaiting_blind_review",
            review_table=str(export),
            review_packet=str(html_path),
            features=len(features),
        )
    if review_decisions is None:
        raise ValueError(
            "Blind review decisions must document recurring/reusable property examples"
        )
    with Path(review_csv).open(newline="") as f:
        reviewed = list(csv.DictReader(f))
    original = {r["review_id"]: r for r in table}
    if len(reviewed) != len(original) or {r["review_id"] for r in reviewed} != set(
        original
    ):
        raise ValueError(
            "Review labels must match the frozen balanced review selection"
        )
    for row in reviewed:
        for key, value in original[row["review_id"]].items():
            if key not in {*LABELS, "reviewer", "notes"} and str(row.get(key)) != str(
                value
            ):
                raise ValueError("Review table modifies frozen proposition provenance")
    decisions = _read(review_decisions)
    if (
        not decisions.get("reviewer")
        or not decisions.get("utility_blind")
        or not decisions.get("examples")
        or decisions.get("revision_count", 0) > 1
    ):
        raise ValueError(
            "A named blind reviewer and qualitative examples are required; at most one documented revision"
        )
    gate = evaluate_review(
        reviewed,
        recurring_properties=decisions.get("recurring_properties", False),
        reusable_features=decisions.get("reusable_features", False),
    )
    gate.update(
        review_hash=digest(reviewed),
        decision_hash=digest(decisions),
        examples=decisions["examples"],
        reviewer=decisions["reviewer"],
    )
    # Incomplete review is resumable. Only finalized pass/fail decisions are frozen.
    snapshot = directory / "reviews" / digest([reviewed, decisions])[:20]
    freeze(snapshot / "labels.json", reviewed)
    freeze(snapshot / "decisions.json", decisions)
    freeze(snapshot / "gate.json", gate)
    if gate["status"] != "pending":
        freeze(directory / "gate1.json", gate)
    return dict(gate=gate, review_snapshot=str(snapshot))


def compare_pilot(
    config, directory, *, review_csv=None, call_review_csv=None, review_decisions=None
):
    if not config.get("revision") or not config.get("comparison"):
        raise ValueError(
            "Blinded comparison requires the documented revised-pilot protocol"
        )
    revised = _complete_records(config, directory, False)
    freeze(directory / "pilot_features.json", revised)
    parent_id = config["revision"]["parent_run"]
    parent = Path(config["output_root"]) / parent_id
    baseline_config = {
        k: v for k, v in config.items() if k not in {"revision", "comparison"}
    }
    baseline_config["run_id"] = parent_id
    original = _complete_records(baseline_config, parent, False)
    preservation = directory / "baseline_preservation.json"
    if preservation.exists():
        for name, expected in _read(preservation)["files"].items():
            if file_hash(parent / name) != expected:
                raise ValueError("Preserved baseline artifact changed: " + name)

    def labels(path):
        if path is None:
            return None
        with Path(path).open(newline="") as f:
            return list(csv.DictReader(f))

    from .comparison import export_comparison

    return export_comparison(
        directory,
        original,
        revised,
        _selection(config, directory, False),
        config["comparison"],
        reviewed_features=labels(review_csv),
        reviewed_calls=labels(call_review_csv),
        decisions=_read(review_decisions) if review_decisions else None,
    )


def export_grouping(config, directory):
    records = _complete_records(config, directory, True)
    outcomes = _selection(config, directory, True)
    freeze(directory / "generated_features.json", records)
    propositions = sorted({normalize_phrase(f) for r in records for f in r["features"]})
    mapping = dict(
        version="v1",
        reviewer="",
        utility_blind=True,
        procedure="Conservative reviewed paraphrases; group by recurring functional or semantic property. Preserve roles, negation and modality. Use outcome text and propositions only.",
        audit=dict(reviewed=0, accepted=0),
        families={},
        assignments={p: "" for p in propositions},
        merges=[],
    )
    freeze(directory / "family_mapping_blank.json", mapping)
    sample = _read(directory / "sample.json")
    review = dict(
        reviewer="",
        utility_blind=True,
        sample_hash=digest(sample),
        overrides={},
        instruction="Review all selected outcome texts and near-template pairs. Assign related templates the same group; use no utilities.",
    )
    freeze(directory / "template_review_blank.json", review)
    from .data import duplicate_report

    duplicates = duplicate_report([r["outcome_text"] for r in outcomes])
    freeze(directory / "template_candidates.json", duplicates)
    return dict(
        status="awaiting_blind_grouping",
        mapping=str(directory / "family_mapping_blank.json"),
        template_review=str(directory / "template_review_blank.json"),
        unique_propositions=len(propositions),
    )


def run_stage(
    config,
    stage,
    *,
    dry_run=False,
    execute_live=False,
    preflight_hash=None,
    review_csv=None,
    call_review_csv=None,
    review_decisions=None,
    family_mapping=None,
    group_review=None,
    embeddings=None,
    resamples=499,
):
    if stage == "reconstruct":
        return reconstruct(
            config["inventory_path"],
            config["archive_path"],
            config["reconstruction_dir"],
            primary_model=config.get("primary_model", "gpt-4o"),
        )
    directory = prepare(config)
    if stage in {"pilot", "expand"}:
        if stage == "expand":
            _gate1(directory)
        plan = _plan(config, directory, stage == "expand")
        pf = preflight(
            plan,
            directory,
            config["generator"],
            config.get("prices"),
            attempts=config.get("attempts", 2),
        )
        pf["authorized_usd"] = config.get("approved_usd", 0)
        from ..budget import Ledger

        ledger_path = Path(config["output_root"]) / "utility_budget" / "budget.jsonl"
        cap = config.get("approved_usd", 0)
        liability = 0.0
        if ledger_path.exists():
            # Read only; do not reserve or acquire a writable ledger during dry run.
            from ..io import read_jsonl

            ledger = Ledger(
                ledger_path, cap=max(cap, 1), stage_caps={"generation": max(cap, 1)}
            )
            ledger.events = read_jsonl(ledger_path)
            liability = ledger.total
        pf.update(
            existing_liability_usd=liability,
            within_budget=pf["remaining_ceiling_usd"] is not None
            and liability + pf["remaining_ceiling_usd"] <= cap,
        )
        # Include authorization/liability in the reviewable preflight hash.
        pf["preflight_hash"] = digest(
            {k: v for k, v in pf.items() if k != "preflight_hash"}
        )
        freeze(directory / "cost_preflights" / (pf["preflight_hash"] + ".json"), pf)
        if dry_run:
            return pf
        if cap <= 0:
            raise ValueError(
                "No separately approved utility-study budget; new spending remains zero"
            )
        if not execute_live:
            raise ValueError(
                "Paid generation requires --execute-live and a reviewed fresh --preflight-hash"
            )
        if preflight_hash != pf["preflight_hash"]:
            raise ValueError("Fresh matching --preflight-hash required")
        if not config.get("capabilities_verified") or not config.get("prices"):
            raise ValueError(
                "Verify generator capabilities and current pricing before paid execution"
            )
        if not pf["within_budget"]:
            raise ValueError(
                "Remaining-stage budget preflight exceeds approved spending"
            )
        from ..environment import load_api_credentials

        load_api_credentials(
            dict(
                root=Path(__file__).resolve().parents[2],
                generator=config["generator"],
                judge=config["generator"],
            )
        )
        return execute(
            plan,
            directory,
            config["generator"],
            config["prices"],
            approved_usd=cap,
            attempts=config.get("attempts", 2),
            budget_dir=ledger_path.parent,
        )
    if stage == "compare-pilot" or (
        stage == "analyze-pilot" and config.get("comparison")
    ):
        return compare_pilot(
            config,
            directory,
            review_csv=review_csv,
            call_review_csv=call_review_csv,
            review_decisions=review_decisions,
        )
    if stage == "analyze-pilot":
        return analyze_pilot(
            config, directory, review_csv=review_csv, review_decisions=review_decisions
        )
    if stage == "group":
        _gate1(directory)
        return export_grouping(config, directory)
    if stage == "analyze":
        gate = _gate1(directory)
        records = _complete_records(config, directory, True)
        if family_mapping is None or group_review is None:
            return export_grouping(config, directory)
        mapping = _read(family_mapping)
        review = _read(group_review)
        sample = _read(directory / "sample.json")
        if (
            not review.get("utility_blind")
            or not review.get("reviewer")
            or review.get("sample_hash") != digest(sample)
        ):
            raise ValueError(
                "Template grouping requires a named blind review of this frozen sample"
            )
        groups = dict(sample["groups"])
        overrides = review.get("overrides", {})
        if not set(overrides) <= set(groups) or any(
            not isinstance(v, str) or not v for v in overrides.values()
        ):
            raise ValueError("Invalid reviewed template group override")
        groups.update(overrides)
        selected = sample["expanded"]
        for original in {sample["groups"][i] for i in selected}:
            if (
                len({groups[i] for i in selected if sample["groups"][i] == original})
                > 1
            ):
                raise ValueError(
                    "Template review may merge automatic groups but must not split matching templates"
                )
        if embeddings is None:
            raise ValueError(
                "Import the prespecified fixed pretrained text embeddings before analysis"
            )
        if _read(embeddings).get("model_id") != config.get(
            "embedding_model_id", "sentence-transformers/all-MiniLM-L6-v2"
        ):
            raise ValueError(
                "Embedding model differs from the identity frozen in the study protocol"
            )
        freeze(directory / "template_review.json", review)
        from .reporting import analyze_study

        manifest = _read(Path(config["reconstruction_dir"]) / "manifest.json")
        utilities = _read(Path(config["reconstruction_dir"]) / "utilities.json")
        if manifest.get("table_hashes", {}).get(
            "utilities", digest(utilities)
        ) != digest(utilities):
            raise ValueError("Normalized utility table hash mismatch")
        snapshot, result = analyze_study(
            directory,
            _selection(config, directory, True),
            utilities,
            records,
            mapping,
            groups,
            embeddings,
            gate,
            primary_model=manifest["primary_model"],
            resamples=resamples,
        )
        return dict(
            report=str(snapshot / "UTILITY_FEATURE_VALIDATION_REPORT.md"),
            recommendation=result["recommendation"],
        )
    raise ValueError("Unknown study stage")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/utility_validation.json")
    parser.add_argument(
        "--stage",
        choices=[
            "reconstruct",
            "pilot",
            "analyze-pilot",
            "compare-pilot",
            "expand",
            "group",
            "analyze",
        ],
        default="pilot",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--preflight-hash")
    parser.add_argument("--download-sources", action="store_true")
    parser.add_argument("--review-csv")
    parser.add_argument("--call-review-csv")
    parser.add_argument("--review-decisions")
    parser.add_argument("--family-mapping")
    parser.add_argument("--group-review")
    parser.add_argument("--embeddings")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--output-root")
    args = parser.parse_args(argv)
    try:
        if args.demo:
            if args.execute_live or args.download_sources:
                raise ValueError("Synthetic demo is offline only")
            from .demo import run_demo

            result = run_demo(
                Path(args.output_root or "artifacts/utility_validation/synthetic_demo")
            )
        else:
            config = _read(args.config)
            if args.output_root:
                config["output_root"] = args.output_root
            if args.download_sources:
                if args.stage != "reconstruct":
                    raise ValueError("Source downloads apply only to reconstruction")
                download_sources(config)
            result = run_stage(
                config,
                args.stage,
                dry_run=args.dry_run,
                execute_live=args.execute_live,
                preflight_hash=args.preflight_hash,
                review_csv=args.review_csv,
                call_review_csv=args.call_review_csv,
                review_decisions=args.review_decisions,
                family_mapping=args.family_mapping,
                group_review=args.group_review,
                embeddings=args.embeddings,
            )
        print(canonical(result))
    except (ValueError, FileNotFoundError, KeyError) as exc:
        print(f"Utility validation: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
