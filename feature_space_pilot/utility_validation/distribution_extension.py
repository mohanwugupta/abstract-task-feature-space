"""Separately authorized, fixed C-prompt extension across categories and utility strata."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from ..budget import Ledger
from ..io import digest, read_jsonl
from .generation import completed, execute, preflight
from .screening import make_plan
from .storage import freeze


def stratified_sample(
    outcomes, utilities, *, required_ids, size=60, bins=10, seed=20261110
):
    lookup = {r["outcome_id"]: r for r in outcomes}
    labels = {
        r["outcome_id"]: r["utility_mean"]
        for r in utilities
        if r["model_id"] == "gpt-4o"
    }
    if (
        len(lookup) != len(outcomes)
        or len(labels) != len(lookup)
        or set(labels) != set(lookup)
    ):
        raise ValueError("Exact complete primary utility mapping required")
    ids = sorted(lookup)
    categories = sorted({r["source_category"] for r in outcomes})
    if size % len(categories) or size % bins or not set(required_ids) <= set(ids):
        raise ValueError("Balanced quotas or required identities invalid")
    ranked = sorted(ids, key=lambda i: (labels[i], i))
    bin_of = {oid: min(bins - 1, k * bins // len(ids)) for k, oid in enumerate(ranked)}
    constraints = []
    quotas = []
    for category in categories:
        constraints.append([int(lookup[i]["source_category"] == category) for i in ids])
        quotas.append(size // len(categories))
    for b in range(bins):
        constraints.append([int(bin_of[i] == b) for i in ids])
        quotas.append(size // bins)
    lower = np.array([int(i in required_ids) for i in ids])
    upper = np.ones(len(ids))
    objective = np.array([int(digest([seed, i])[:12], 16) / 16**12 for i in ids])
    fit = milp(
        objective,
        integrality=np.ones(len(ids)),
        bounds=Bounds(lower, upper),
        constraints=LinearConstraint(np.array(constraints), quotas, quotas),
        options=dict(time_limit=30),
    )
    if not fit.success:
        raise ValueError("Prespecified balanced sample infeasible: " + str(fit.message))
    selected = [oid for oid, v in zip(ids, fit.x) if v > 0.5]
    if len(selected) != size or not set(required_ids) <= set(selected):
        raise ValueError("Invalid sample solver result")
    rows = [
        {k: lookup[i][k] for k in ("outcome_id", "outcome_text", "source_category")}
        for i in selected
    ]
    return dict(
        outcomes=rows,
        category_counts=dict(
            sorted(Counter(r["source_category"] for r in rows).items())
        ),
        bin_counts=dict(sorted(Counter(str(bin_of[i]) for i in selected).items())),
        private_sampling_strata={i: bin_of[i] for i in selected},
        seed=seed,
        size=size,
        procedure="Binary integer selection: exact equal category and utility-rank-bin quotas; required prior12; deterministic hash cost.",
        limitation="Outcome sampling uses released utility ranks, so this is a deliberately stratified feasibility sample, not an IID population sample. No feature or predictive-performance criterion selects outcomes.",
    )


def split_plan(plan, existing):
    lookup = {r["job_id"]: r for r in existing}
    if len(lookup) != len(existing):
        raise ValueError("Duplicate prior completed job")
    return [lookup[j["job_id"]] for j in plan if j["job_id"] in lookup], [
        j for j in plan if j["job_id"] not in lookup
    ]


def prepare(config):
    root = Path(config["output_root"]) / config["run_id"]
    source = Path(config["reconstruction_dir"])
    screen = Path(config["screening_root"])
    protocol = json.loads((screen / "protocol.json").read_text())
    split = json.loads((screen / "split.json").read_text())
    sample = stratified_sample(
        json.loads((source / "outcomes.json").read_text()),
        json.loads((source / "utilities.json").read_text()),
        required_ids=split["pilot_ids"],
        size=config["sample_size"],
        bins=config["utility_bins"],
        seed=config["seed"],
    )
    freeze(root / "sample_manifest.json", sample)
    frozen = dict(
        generator=config["generator"],
        template=protocol["templates"]["C"],
        sample_hash=digest(sample),
        authorization=config["authorization"],
        repetitions=2,
        representation="screen_C_fewshot",
    )
    freeze(root / "protocol.json", frozen)
    full_plan = make_plan(
        sample["outcomes"],
        ["C"],
        config["generator"],
        {"C": protocol["templates"]["C"]},
    )
    existing = [
        r
        for rd in ("round1", "round2")
        for r in completed(screen / rd)
        if r["prompt_family"] == "C"
    ]
    reused, new = split_plan(full_plan, existing)
    freeze(root / "reused_records.json", reused)
    return root, full_plan, new, reused


def cost_preflight(config):
    root, full, new, reused = prepare(config)
    result = preflight(new, root, config["generator"], config["prices"], attempts=2)
    ledger = Ledger(
        Path(config["output_root"]) / "utility_budget/budget.jsonl",
        cap=config["approved_usd"],
        stage_caps={"generation": config["approved_usd"]},
    )
    ledger.events = read_jsonl(ledger.path) if ledger.path.exists() else []
    result.update(
        full_cohort_calls=len(full),
        reused_calls=len(reused),
        new_planned_calls=len(new),
        existing_liability_usd=ledger.total,
        authorized_usd=config["approved_usd"],
        within_budget=result["remaining_ceiling_usd"] is not None
        and ledger.total + result["remaining_ceiling_usd"] <= config["approved_usd"],
    )
    result["preflight_hash"] = digest(
        {k: v for k, v in result.items() if k != "preflight_hash"}
    )
    freeze(root / "cost_preflights" / (result["preflight_hash"] + ".json"), result)
    return result


def run(config, *, execute_live=False, preflight_hash=None, client=None):
    pf = cost_preflight(config)
    if not execute_live:
        return pf
    if preflight_hash != pf["preflight_hash"] or not pf["within_budget"]:
        raise ValueError("Fresh budget-covered preflight hash required")
    if client is None:
        from ..environment import load_api_credentials

        load_api_credentials(
            dict(
                root=Path(__file__).resolve().parents[2],
                generator=config["generator"],
                judge=config["generator"],
            )
        )
    root, full, new, reused = prepare(config)
    result = execute(
        new,
        root,
        config["generator"],
        config["prices"],
        approved_usd=config["approved_usd"],
        attempts=2,
        client=client,
        budget_dir=Path(config["output_root"]) / "utility_budget",
        retain_transport_failures=True,
    )
    freeze(root / "execution_checks" / (digest(result) + ".json"), result)
    if result["completed_calls"] == len(new):
        all_records = {r["job_id"]: r for r in reused + completed(root)}
        freeze(
            root / "generated_features.json", [all_records[j["job_id"]] for j in full]
        )
        if not (root / "execution_result.json").exists():
            freeze(root / "execution_result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/utility_distribution_extension.json"
    )
    parser.add_argument(
        "--stage", choices=("sample", "preflight", "run"), required=True
    )
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--preflight-hash")
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.stage == "sample":
        root, full, new, reused = prepare(config)
        result = dict(
            root=str(root),
            cohort_calls=len(full),
            new_calls=len(new),
            reused_calls=len(reused),
        )
    elif args.stage == "preflight":
        result = cost_preflight(config)
    else:
        result = run(
            config, execute_live=args.execute_live, preflight_hash=args.preflight_hash
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
