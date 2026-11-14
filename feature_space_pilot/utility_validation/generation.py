"""Independent budget, immutable attempts, and resumable generation only (no judges)."""

import json
import math
from pathlib import Path
from urllib.error import HTTPError

from ..budget import Ledger, estimate_cost
from ..clients import HostedClient, build_payload
from ..io import digest
from ..token_accounting import count_payload
from .prompts import prompt, schema, parse_generation
from .storage import exclusive, freeze


def jobs(outcomes, settings, *, revision=None):
    if len({r["outcome_id"] for r in outcomes}) != len(outcomes):
        raise ValueError("Duplicate outcome IDs in generation plan")
    result = []
    for outcome in outcomes:
        for family in ("P0", "P1", "P2"):
            p = prompt(outcome, family, revision=revision)
            for repetition in (1, 2):
                job = dict(
                    outcome_id=outcome["outcome_id"],
                    prompt_family=family,
                    repetition=repetition,
                    prompt=p,
                    settings=settings,
                    temperature=0.8,
                    schema=schema(outcome["outcome_id"]),
                )
                job["input_hash"] = digest(job)
                job["job_id"] = "ug_" + job["input_hash"][:24]
                result.append(job)
    return result


def _receipts(directory):
    receipts = []
    for path in sorted((Path(directory) / "raw").glob("*.json")):
        r = json.loads(path.read_text())
        job = r["job"]
        if (
            digest({k: v for k, v in job.items() if k not in {"job_id", "input_hash"}})
            != job["input_hash"]
        ):
            raise ValueError("Corrupt immutable generation input hash")
        if r["response_hash"] != digest([r["raw"], r["usage"]]):
            raise ValueError("Corrupt immutable response hash")
        receipts.append(r)
    return receipts


def _parsed(receipt):
    if receipt["usage"].get("finish_reason") != "stop":
        raise ValueError("Incomplete or refused response")
    job = receipt["job"]
    return dict(
        job_id=job["job_id"],
        outcome_id=job["outcome_id"],
        prompt_family=job["prompt_family"],
        repetition=job["repetition"],
        features=parse_generation(receipt["raw"], job["outcome_id"]),
        generator=job["settings"]["model_id"],
        prompt_version=job["prompt"]["version"],
        input_hash=job["input_hash"],
        raw_path=receipt["raw_path"],
        usage=receipt["usage"],
    )


def completed(directory):
    result = {}
    for r in _receipts(directory):
        try:
            parsed = _parsed(r)
        except ValueError:
            continue
        if parsed["job_id"] in result:
            raise ValueError("Duplicate successful job receipt")
        result[parsed["job_id"]] = parsed
    return list(result.values())


def preflight(plan, directory, settings, prices=None, *, attempts=2):
    if type(attempts) is not int or not 1 <= attempts <= 2:
        raise ValueError("One or two attempts permitted")
    done = {r["job_id"] for r in completed(directory)}
    receipts = _receipts(directory)
    details = []
    cost = 0.0
    input_tokens = 0
    outputs = 0
    remaining_calls = 0
    for job in plan:
        if job["job_id"] in done:
            continue
        used = sum(r["job"]["job_id"] == job["job_id"] for r in receipts)
        left = max(0, attempts - used)
        payload = build_payload(
            settings,
            system=job["prompt"]["system"],
            user=job["prompt"]["user"],
            schema=job["schema"],
            temperature=0.8,
        )
        tokens = count_payload(payload, settings)
        if tokens["input_token_bound"] > settings["max_input_tokens"]:
            raise ValueError("Prompt exceeds configured token envelope")
        amount = (
            estimate_cost(
                prices, tokens["input_token_bound"], settings["max_output_tokens"]
            )
            if prices
            else None
        )
        details.append(
            dict(
                job_id=job["job_id"],
                remaining_attempts=left,
                token_count=tokens,
                per_attempt_ceiling_usd=amount,
                exhausted=left == 0,
            )
        )
        input_tokens += left * tokens["input_token_bound"]
        outputs += left * settings["max_output_tokens"]
        remaining_calls += left
        if amount is not None:
            cost += left * amount
    result = dict(
        planned_calls=len(plan),
        completed_calls=sum(j["job_id"] in done for j in plan),
        remaining_jobs=len(details),
        remaining_calls=remaining_calls,
        input_token_bound=input_tokens,
        output_token_bound=outputs,
        remaining_ceiling_usd=cost if prices else None,
        pricing_available=prices is not None,
        details=details,
        prices=prices,
        method="Frozen payload tokens plus framing reserve; full output ceiling and remaining retries",
    )
    result["preflight_hash"] = digest(result)
    return result


def execute(
    plan,
    directory,
    settings,
    prices,
    *,
    approved_usd=0,
    client=None,
    attempts=2,
    budget_dir=None,
    retain_transport_failures=False,
):
    if (
        type(approved_usd) not in (float, int)
        or not math.isfinite(approved_usd)
        or approved_usd <= 0
    ):
        raise ValueError(
            "No separately approved utility-study budget; authorized new spending is zero"
        )
    if prices["model_id"] != settings["model_id"]:
        raise ValueError("Price and generator model identities differ")
    directory = Path(directory)
    budget_dir = Path(budget_dir or directory)
    with exclusive(directory):
        with Ledger(
            budget_dir / "budget.jsonl",
            cap=approved_usd,
            stage_caps={"generation": approved_usd},
        ) as ledger:
            receipts = _receipts(directory)
            failures = []
            if retain_transport_failures:
                for path in sorted((directory / "transport_failures").glob("*.json")):
                    failure = json.loads(path.read_text())
                    if failure.get("failure_hash") != digest(
                        {k: v for k, v in failure.items() if k != "failure_hash"}
                    ):
                        raise ValueError("Corrupt transport-failure evidence")
                    prior = ledger._balances().get(failure["ticket"])
                    if (
                        failure.get("http_status") not in (502, 503, 504)
                        or prior is None
                        or prior["job_id"]
                        != failure["job"]["job_id"] + ":" + str(failure["attempt"])
                        or failure.get("usage") is not None
                    ):
                        raise ValueError(
                            "Transport failure must retain its exact unknown-usage reservation"
                        )
                    failures.append(failure)
            # Recover interrupted local settlement from durable provider receipts.
            for receipt in receipts:
                prior = ledger._balances().get(receipt["ticket"])
                if prior is None:
                    raise ValueError("Generation receipt lacks its budget reservation")
                if not prior.get("settled"):
                    ledger.settle(
                        receipt["ticket"], receipt["usage"], receipt["prices"]
                    )
            retained = {f["ticket"] for f in failures}
            if any(
                not r.get("settled") and ticket not in retained
                for ticket, r in ledger._balances().items()
            ):
                raise ValueError(
                    "Unresolved API liability; recover provider receipt before retrying"
                )
            pf = preflight(plan, directory, settings, prices, attempts=attempts)
            if pf["remaining_ceiling_usd"] + ledger.total > approved_usd + 1e-12:
                raise ValueError(
                    "Whole remaining stage exceeds independently approved budget"
                )
            freeze(directory / "preflights" / (pf["preflight_hash"] + ".json"), pf)
            done = {r["job_id"] for r in completed(directory)}
            client = client or HostedClient(settings)
            for job in plan:
                if job["settings"] != settings:
                    raise ValueError("Frozen job and execution settings differ")
                if job["job_id"] in done:
                    continue
                used = max(
                    [
                        r["attempt"]
                        for r in receipts + failures
                        if r["job"]["job_id"] == job["job_id"]
                    ],
                    default=0,
                )
                for attempt in range(used + 1, attempts + 1):
                    payload = build_payload(
                        settings,
                        system=job["prompt"]["system"],
                        user=job["prompt"]["user"],
                        schema=job["schema"],
                        temperature=0.8,
                    )
                    tokens = count_payload(payload, settings)
                    amount = estimate_cost(
                        prices,
                        tokens["input_token_bound"],
                        settings["max_output_tokens"],
                    )
                    ticket = ledger.reserve(
                        job["job_id"] + f":{attempt}", "generation", amount
                    )
                    try:
                        raw, usage = client.complete(
                            system=job["prompt"]["system"],
                            user=job["prompt"]["user"],
                            schema=job["schema"],
                            temperature=0.8,
                        )
                    except HTTPError as error:
                        if not retain_transport_failures or error.code not in (
                            502,
                            503,
                            504,
                        ):
                            raise
                        failure = dict(
                            job=job,
                            attempt=attempt,
                            ticket=ticket,
                            http_status=error.code,
                            usage=None,
                            accounting="Full original reservation retained; provider usage unknown.",
                            evidence="Transport returned an HTTP error; no successful output was received.",
                        )
                        failure["failure_hash"] = digest(failure)
                        freeze(
                            directory
                            / "transport_failures"
                            / f"{job['job_id']}_{attempt}.json",
                            failure,
                        )
                        failures.append(failure)
                        continue
                    path = directory / "raw" / f"{job['job_id']}_{attempt}.json"
                    receipt = dict(
                        job=job,
                        attempt=attempt,
                        ticket=ticket,
                        raw=raw,
                        usage=usage,
                        response_hash=digest([raw, usage]),
                        raw_path=str(path),
                        prices=prices,
                        token_envelope=tokens,
                        run_id=directory.name,
                    )
                    freeze(path, receipt)
                    receipts.append(receipt)
                    ledger.settle(ticket, usage, prices)
                    try:
                        _parsed(receipt)
                    except ValueError:
                        continue
                    done.add(job["job_id"])
                    break
            return dict(
                completed_calls=sum(j["job_id"] in done for j in plan),
                planned_calls=len(plan),
                budget=ledger.report(),
            )
