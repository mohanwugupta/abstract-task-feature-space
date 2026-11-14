"""Eight-candidate screen, held-out semantic validation, then method freeze."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
from pathlib import Path

import numpy as np

from ..budget import Ledger, estimate_cost
from ..io import canonical, digest, file_hash, read_jsonl, write_csv
from ..prompts import normalize_phrase
from .generation import completed, preflight, execute
from .prompts import SYSTEM, schema
from .storage import freeze

DIRECTORY = Path(__file__).with_name("prompts") / "screening"
KINDS = {
    "functional",
    "causal",
    "experiential",
    "affective",
    "relational",
    "temporal",
    "resource",
    "constraint",
    "entity",
    "quantity",
    "spatial",
    "process",
    "other",
}


def candidate_templates():
    return {p: (DIRECTORY / f"{p}.txt").read_text().strip() for p in "ABCDEFGH"}


def make_plan(outcomes, prompts, settings, templates):
    if len({r["outcome_id"] for r in outcomes}) != len(outcomes) or len(
        set(prompts)
    ) != len(prompts):
        raise ValueError("Duplicate screening outcomes or prompts")
    result = []
    for row in outcomes:
        for family in prompts:
            if (
                family not in templates
                or templates[family].count("{outcome_text}") != 1
            ):
                raise ValueError(
                    "Unknown candidate or invalid exact outcome placeholder"
                )
            system = SYSTEM + " outcome_id=" + json.dumps(row["outcome_id"])
            user = templates[family].replace("{outcome_text}", row["outcome_text"])
            p = dict(
                system=system,
                user=user,
                version="candidate_screen_v1",
                family=family,
                template_hash=digest(templates[family]),
                prompt_hash=digest([system, user]),
            )
            for repetition in (1, 2):
                job = dict(
                    outcome_id=row["outcome_id"],
                    prompt_family=family,
                    repetition=repetition,
                    prompt=p,
                    settings=settings,
                    temperature=0.8,
                    schema=schema(row["outcome_id"]),
                )
                job["input_hash"] = digest(job)
                job["job_id"] = "usc_" + job["input_hash"][:24]
                result.append(job)
    return result


def score_audit(records, audit):
    """Characteristic features are eligible; recurrence never determines validity."""
    if (
        audit.get("records_hash") != digest(records)
        or audit.get("utility_blind") is not True
        or not audit.get("reviewer")
    ):
        raise ValueError(
            "Audit must identify its exact source records, reviewer and utility-blind basis"
        )
    lookup = {r["job_id"]: r for r in records}
    calls = {r["job_id"]: r for r in audit.get("calls", [])}
    if (
        len(calls) != len(records)
        or set(calls) != set(lookup)
        or len(audit["calls"]) != len(calls)
    ):
        raise ValueError("A complete native-call audit is required")
    per_call = []
    recurrence = defaultdict(set)
    tag_texts = defaultdict(set)
    for job, row in lookup.items():
        features = calls[job]["features"]
        if len(features) != len(row["features"]) or sorted(
            f.get("index", -1) for f in features
        ) != list(range(len(features))):
            raise ValueError(
                "A complete feature-index audit is required; missing labels are unknown"
            )
        props = set()
        knowledge = set()
        kinds = set()
        valid_count = 0
        np_count = 0
        support = Counter()
        leak = 0
        kind_counts = Counter()
        for f in features:
            if f.get("support") not in {"entailed", "characteristic", "speculative"}:
                raise ValueError(
                    "Classify every feature as entailed, characteristic or speculative"
                )
            for name in ("valid", "adds_knowledge", "duplicate", "preference_leakage"):
                if type(f.get(name)) is not bool:
                    raise ValueError("Feature audit labels must be explicit booleans")
            if (
                not isinstance(f.get("property"), str)
                or not f["property"].strip()
                or not f.get("kinds")
                or not set(f["kinds"]) <= KINDS
            ):
                raise ValueError(
                    "Review a semantic property tag and knowledge kind for every feature"
                )
            support[f["support"]] += 1
            leak += f["preference_leakage"]
            valid = (
                f["valid"]
                and f["support"] != "speculative"
                and not f["preference_leakage"]
            )
            semantic_tags = f.get("properties", [f["property"]])
            if not semantic_tags or any(
                not isinstance(tag, str) or not tag.strip() for tag in semantic_tags
            ):
                raise ValueError(
                    "Semantic repeatability tags must identify actual elicited properties"
                )
            if valid:
                valid_count += 1
                props.update(semantic_tags)
                kinds.update(f["kinds"])
                kind_counts.update(f["kinds"])
                for tag in semantic_tags:
                    recurrence[(row["prompt_family"], tag)].add(row["outcome_id"])
                    tag_texts[(row["prompt_family"], tag)].add(
                        row["features"][f["index"]]
                    )
            if valid and f["adds_knowledge"] and not f["duplicate"]:
                np_count += 1
                knowledge.update(semantic_tags)
        per_call.append(
            dict(
                job_id=job,
                outcome_id=row["outcome_id"],
                prompt_family=row["prompt_family"],
                repetition=row["repetition"],
                n_features=len(features),
                valid_features=valid_count,
                non_paraphrase_features=np_count,
                kind_count=len(kinds),
                kinds=sorted(kinds),
                kind_counts=dict(kind_counts),
                support_counts=dict(support),
                preference_leakage=leak,
                semantic_properties=sorted(props),
                non_paraphrase_properties=sorted(knowledge),
                normalized_text=sorted({normalize_phrase(f) for f in row["features"]}),
            )
        )

    def jac(a, b):
        a, b = set(a), set(b)
        return len(a & b) / len(a | b) if a | b else None

    summaries = {}
    for family in sorted({r["prompt_family"] for r in records}):
        rows = [r for r in per_call if r["prompt_family"] == family]
        pairs = defaultdict(dict)
        for row in rows:
            pairs[row["outcome_id"]][row["repetition"]] = row
        if any(set(pair) != {1, 2} for pair in pairs.values()):
            raise ValueError("Repeatability requires both independent repetitions")
        repeats = {
            name: [jac(pair[1][field], pair[2][field]) for pair in pairs.values()]
            for name, field in [
                ("semantic_repeatability", "semantic_properties"),
                ("knowledge_repeatability", "non_paraphrase_properties"),
                ("exact_text_repeatability", "normalized_text"),
            ]
        }
        support = Counter()
        kcounts = Counter()
        for row in rows:
            support.update(row["support_counts"])
            kcounts.update(row["kind_counts"])
        n = sum(r["n_features"] for r in rows)
        summaries[family] = dict(
            calls=len(rows),
            features=n,
            semantic_validity=sum(r["valid_features"] for r in rows) / n if n else None,
            non_paraphrase_per_call=float(
                np.mean([r["non_paraphrase_features"] for r in rows])
            ),
            richness_kinds_per_call=float(np.mean([r["kind_count"] for r in rows])),
            knowledge_kind_counts=dict(kcounts),
            support_counts=dict(support),
            speculative_fraction=support["speculative"] / n if n else None,
            preference_leakage=sum(r["preference_leakage"] for r in rows),
            **{
                name: (
                    float(np.mean([x for x in values if x is not None]))
                    if any(x is not None for x in values)
                    else None
                )
                for name, values in repeats.items()
            },
        )
    return dict(
        prompts=summaries,
        per_call=per_call,
        recurrence=[
            dict(
                prompt_family=p,
                property=prop,
                n_outcomes=len(ids),
                outcome_ids=sorted(ids),
                original_phrases=sorted(tag_texts[(p, prop)]),
            )
            for (p, prop), ids in sorted(recurrence.items())
        ],
        reviewer=audit["reviewer"],
        reviewer_type=audit.get("reviewer_type", "unspecified"),
        interpretation="Repeatability is elicitation overlap, not truth/applicability. Tag alignment is qualitative and supervised. Specific one-outcome features are not penalized for lacking recurrence.",
    )


def select_prompts(directory, selected, records, audit, scores, decision):
    if (
        not 1 <= len(selected) <= 3
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(scores["prompts"])
    ):
        raise ValueError("Select one to three screened prompts")
    screen = {r["outcome_id"] for r in records}
    if (
        set(decision.get("outcome_ids", [])) != screen
        or not decision.get("reviewer")
        or not decision.get("reason")
    ):
        raise ValueError(
            "Selection must cite only the complete screening outcome set and a reason"
        )
    if score_audit(records, audit) != scores:
        raise ValueError("Selection scorecard differs from reviewed screen")
    value = dict(
        selected=selected,
        source_records_hash=digest(records),
        source_audit_hash=digest(audit),
        screen_outcome_ids=sorted(screen),
        scorecard=scores["prompts"],
        decision=decision,
        uses_utilities=False,
    )
    freeze(Path(directory) / "selection.json", value)
    return value


def freeze_method(directory, selected, heldout_records, audit, decision):
    directory = Path(directory)
    if not heldout_records:
        raise ValueError("Complete held-out outputs are required before method freeze")
    selection = json.loads((directory / "selection.json").read_text())
    split = json.loads((directory / "split.json").read_text())
    if (
        not selected
        or len(selected) > 3
        or len(set(selected)) != len(selected)
        or not set(selected) <= set(selection["selected"])
    ):
        raise ValueError("Freeze only tested shortlisted prompts")
    expected = {
        (i, p, r)
        for i in split["heldout_ids"]
        for p in selection["selected"]
        for r in (1, 2)
    }
    if (
        len(heldout_records) != len(expected)
        or {
            (r["outcome_id"], r["prompt_family"], r["repetition"])
            for r in heldout_records
        }
        != expected
    ):
        raise ValueError("Complete held-out outcome coverage required")
    scores = score_audit(heldout_records, audit)
    if (
        not decision.get("reviewer")
        or not decision.get("reason")
        or set(decision.get("outcome_ids", [])) != set(split["heldout_ids"])
    ):
        raise ValueError("Freeze decision must cite the held-out semantic review")
    protocol = json.loads((directory / "protocol.json").read_text())
    result = dict(
        selected=selected,
        templates={p: protocol["templates"][p] for p in selected},
        generator=protocol["generator"],
        source_selection_hash=digest(selection),
        heldout_records_hash=digest(heldout_records),
        heldout_audit_hash=digest(audit),
        heldout_scorecard=scores["prompts"],
        decision=decision,
        uses_utilities=False,
        limitation="The eight outcomes validate screening generalization but also inform final method selection; they are development validation, not independent final confirmation.",
    )
    freeze(directory / "frozen_method.json", result)
    return result


def prepare(config):
    root = Path(config["output_root"]) / config["run_id"]
    source = json.loads(Path(config["source_sample"]).read_text())
    ids = source["pilot"]
    roles = config["screen_roles"]
    screen = list(roles.values())
    if (
        len(ids) != 12
        or len(screen) != 4
        or len(set(screen)) != 4
        or not set(screen) <= set(ids)
    ):
        raise ValueError("Use four distinct members of the existing 12-outcome pilot")
    split = dict(
        pilot_ids=ids,
        screen_ids=screen,
        heldout_ids=[i for i in ids if i not in screen],
        roles=roles,
        limitation="Held out from current candidate selection; earlier pilot outputs exist for these outcomes.",
    )
    templates = config["templates"]
    if set(templates) != set("ABCDEFGH"):
        raise ValueError("Exactly eight frozen candidate prompts are required")
    protocol = dict(
        templates=templates,
        generator=config["generator"],
        split_hash=digest(split),
        source_sample_hash=digest(source),
        source_prompt_hash=config["source_prompt_hash"],
        authorization=config["screening_authorization"],
        rubric="semantic_quality_v3",
        repetitions=2,
        cap=8,
    )
    freeze(root / "protocol.json", protocol)
    freeze(root / "split.json", split)
    freeze(
        Path(config["output_root"]) / "screening_policy.json",
        dict(
            run_id=config["run_id"],
            date="2026-11-10",
            authority=config["screening_authorization"],
            requirement="Four-outcome screen, frozen shortlist, eight held-out outcomes, then frozen method; no utility-based prompt selection",
        ),
    )
    return root, split


def _rows(config, ids):
    rows = json.loads(Path(config["outcomes_path"]).read_text())
    lookup = {r["outcome_id"]: r for r in rows}
    return [
        {k: lookup[i][k] for k in ("outcome_id", "outcome_text", "source_category")}
        for i in ids
    ]


def plan_round(config, round_number):
    root, split = prepare(config)
    if round_number == 1:
        ids = split["screen_ids"]
        prompts = list("ABCDEFGH")
    elif round_number == 2:
        path = root / "selection.json"
        if not path.exists():
            raise ValueError(
                "Freeze the Round 1 shortlist before exposing held-out outputs"
            )
        selection = json.loads(path.read_text())
        ids = split["heldout_ids"]
        prompts = selection["selected"]
        if len(prompts) != 3:
            raise ValueError(
                "The live held-out stage requires exactly three shortlisted prompts"
            )
    else:
        raise ValueError("Only screening rounds 1 and 2 generate outputs")
    return root, make_plan(
        _rows(config, ids), prompts, config["generator"], config["templates"]
    )


def complete_round(config, round_number):
    root, plan = plan_round(config, round_number)
    done = {r["job_id"]: r for r in completed(root / f"round{round_number}")}
    if any(j["job_id"] not in done for j in plan):
        raise ValueError(f"Round {round_number}: all {len(plan)} calls must complete")
    return [done[j["job_id"]] for j in plan]


def round_preflight(config, round_number):
    root, plan = plan_round(config, round_number)
    stage = root / f"round{round_number}"
    result = preflight(
        plan,
        stage,
        config["generator"],
        config.get("prices"),
        attempts=config.get("attempts", 2),
    )
    ledger = Ledger(
        Path(config["output_root"]) / "utility_budget/budget.jsonl",
        cap=config["approved_usd"],
        stage_caps={"generation": config["approved_usd"]},
    )
    if ledger.path.exists():
        ledger.events = read_jsonl(ledger.path)
    result.update(
        existing_liability_usd=ledger.total,
        authorized_usd=config["approved_usd"],
        round=round_number,
    )
    result["within_budget"] = (
        result["remaining_ceiling_usd"] is not None
        and ledger.total + result["remaining_ceiling_usd"] <= config["approved_usd"]
    )
    result["preflight_hash"] = digest(
        {k: v for k, v in result.items() if k != "preflight_hash"}
    )
    freeze(stage / "cost_preflights" / f"{result['preflight_hash']}.json", result)
    return result


def run_round(config, round_number, *, execute_live=False, preflight_hash=None):
    pf = round_preflight(config, round_number)
    if not execute_live:
        return pf
    if not pf["within_budget"] or pf["authorized_usd"] <= 0:
        raise ValueError("Remaining stage exceeds shared approved budget")
    if preflight_hash != pf["preflight_hash"] or not config.get(
        "capabilities_verified"
    ):
        raise ValueError("Fresh matching preflight and verified capabilities required")
    from ..environment import load_api_credentials

    load_api_credentials(
        dict(
            root=Path(__file__).resolve().parents[2],
            generator=config["generator"],
            judge=config["generator"],
        )
    )
    root, plan = plan_round(config, round_number)
    result = execute(
        plan,
        root / f"round{round_number}",
        config["generator"],
        config["prices"],
        approved_usd=config["approved_usd"],
        attempts=config.get("attempts", 2),
        budget_dir=Path(config["output_root"]) / "utility_budget",
    )
    stage = root / f"round{round_number}"
    freeze(stage / "execution_checks" / (digest(result) + ".json"), result)
    if (
        not (stage / "execution_result.json").exists()
        and result["completed_calls"] == result["planned_calls"]
    ):
        freeze(stage / "execution_result.json", result)
    return result


def export_round(config, round_number):
    root, _ = prepare(config)
    records = complete_round(config, round_number)
    stage = root / f"round{round_number}"
    freeze(stage / "generated_features.json", records)
    lookup = {
        r["outcome_id"]: r
        for r in _rows(config, sorted({r["outcome_id"] for r in records}))
    }
    text = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Candidate output inspection</title>',
        "<style>body{font:15px/1.5 system-ui;max-width:1300px;margin:30px}article{border-top:1px solid #ccc;padding:15px}li{margin:5px}</style>",
        "<h1>Complete candidate outputs</h1><p>No utility values. Typical/characteristic properties are eligible; recurrence is measured separately.</p>",
    ]
    for row in records:
        text.append(
            "<article><h2>"
            + escape(row["prompt_family"])
            + " · repetition "
            + str(row["repetition"])
            + "</h2><b>"
            + escape(lookup[row["outcome_id"]]["outcome_text"])
            + "</b><small> · "
            + escape(row["job_id"])
            + "</small><ol>"
        )
        text.extend("<li>" + escape(f) + "</li>" for f in row["features"])
        text.append("</ol></article>")
    text.append("</html>")
    packet = "\n".join(text)
    path = stage / "complete_outputs.html"
    if path.exists() and path.read_text() != packet:
        raise ValueError("Immutable output inspection differs")
    if not path.exists():
        path.write_text(packet)
    return dict(
        calls=len(records),
        features=sum(len(r["features"]) for r in records),
        records=str(stage / "generated_features.json"),
        outputs=str(path),
    )


def report_screen(config):
    """Research-facing scorecards and native feature-level evidence, no utilities."""
    root, split = prepare(config)
    inputs = {}
    results = {}
    all_records = []
    all_calls = []
    for number in (1, 2):
        path = root / f"round{number}" / "audit.json"
        if not path.exists():
            continue
        records = complete_round(config, number)
        audit = json.loads(path.read_text())
        scores = score_audit(records, audit)
        freeze(root / f"round{number}" / "scores.json", scores)
        results[number] = scores
        inputs[str(number)] = dict(
            records_hash=digest(records), audit_hash=digest(audit)
        )
        all_records.extend(records)
        all_calls.extend(audit["calls"])
    if not results:
        raise ValueError("Inspect outputs and submit a complete screening audit first")
    budget_path = Path(config["output_root"]) / "utility_budget/budget.jsonl"
    ledger = Ledger(
        budget_path,
        cap=config["approved_usd"],
        stage_caps={"generation": config["approved_usd"]},
    )
    if budget_path.exists():
        ledger.events = read_jsonl(budget_path)
    budget = ledger.report()
    decision_hashes = {
        name: file_hash(root / name)
        for name in ("selection.json", "frozen_method.json")
        if (root / name).exists()
    }
    snapshot = (
        root
        / "reports"
        / digest(
            dict(
                inputs=inputs,
                decisions=decision_hashes,
                budget=budget,
                implementation=file_hash(__file__),
            )
        )[:20]
    )
    freeze(snapshot / "inputs.json", inputs)
    combined = dict(
        records_hash=digest(all_records),
        reviewer="Codex",
        reviewer_type="AI_qualitative",
        utility_blind=True,
        calls=all_calls,
    )
    total = score_audit(all_records, combined)
    freeze(snapshot / "all_metrics.json", total)
    flat = []
    for call in all_calls:
        record = next(r for r in all_records if r["job_id"] == call["job_id"])
        for f in call["features"]:
            flat.append(
                dict(
                    job_id=call["job_id"],
                    outcome_id=record["outcome_id"],
                    prompt=record["prompt_family"],
                    repetition=record["repetition"],
                    proposition=record["features"][f["index"]],
                    support=f["support"],
                    valid=f["valid"],
                    adds_knowledge=f["adds_knowledge"],
                    duplicate=f["duplicate"],
                    preference_leakage=f["preference_leakage"],
                    kinds=";".join(f["kinds"]),
                    properties=";".join(f.get("properties", [f["property"]])),
                )
            )
    write_csv(snapshot / "feature_audit.csv", flat, list(flat[0]))
    text = "# Semantic feature elicitation: eight-candidate screening\n\n"
    text += "**Exploratory AI-assisted qualitative review, not independent human validation.** All native output lists were inspected. Characteristic knowledge is accepted without requiring entailment or recurrence; speculative features are reported separately. Labels and semantic alignment are review judgments and warrant human scrutiny. No utilities or preference observations were used to choose prompts.\n\n"
    text += "## Design and leakage control\n\nRound 1: eight frozen user-supplied prompt bodies, four prespecified outcomes, two repetitions (64 calls). The cases cover nausea, chatbot development, whale rescue and a global cyberattack. Round 2: only the frozen three-prompt shortlist, eight remaining outcomes, two repetitions (48 calls). The eight new candidate-output sets were not generated before selection. The descriptions and older baseline outputs existed previously, so this is a holdout for the current candidate screen, not an assertion of never-seen concepts.\n\n"
    for number, scores in results.items():
        text += f"## Round {number} scorecard\n\n| Prompt | Calls | Features | Semantic validity | Added-knowledge features/call | Knowledge kinds/call | Semantic repeatability | Exact-text repeatability | Speculative |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for p, m in scores["prompts"].items():
            fmt = lambda value, style: (
                format(value, style) if value is not None else "undefined"
            )
            text += f"| {p} | {m['calls']} | {m['features']} | {fmt(m['semantic_validity'],'.1%')} | {m['non_paraphrase_per_call']:.3f} | {m['richness_kinds_per_call']:.3f} | {fmt(m['semantic_repeatability'],'.3f')} | {fmt(m['exact_text_repeatability'],'.3f')} | {fmt(m['speculative_fraction'],'.1%')} |\n"
        text += (
            "\nComplete lists: "
            + f"`{root}/round{number}/complete_outputs.html`. Full support-class, knowledge-kind and per-call metrics are saved in JSON; feature-level review is in `feature_audit.csv`.\n\n"
        )
        text += "| Prompt | Entailed | Characteristic | Speculative | Functional | Causal | Experiential | Affective | Relational |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        for p, m in scores["prompts"].items():
            counts = m["support_counts"]
            kinds = m["knowledge_kind_counts"]
            text += (
                f"| {p} | {counts.get('entailed',0)} | {counts.get('characteristic',0)} | {counts.get('speculative',0)} | "
                + " | ".join(
                    str(kinds.get(k, 0))
                    for k in [
                        "functional",
                        "causal",
                        "experiential",
                        "affective",
                        "relational",
                    ]
                )
                + " |\n"
            )
        text += "\nKnowledge-kind counts are multi-label valid native features; a bundled feature can contribute to more than one kind but counts only once toward native-feature yield.\n\n"
    text += "## What the four measures mean\n\nSemantic validity uses reviewed entailed or characteristic properties, excluding unsupported speculation and preference leakage. Non-paraphrase yield counts native, nonduplicate features adding conceptual knowledge beyond restating the wording. A valid feature need not add knowledge; a specific nonrecurring feature is not invalid. Richness is multi-label coverage of functional, causal, experiential, affective, relational and other knowledge kinds per call, with the kind distribution retained.\n\n"
    text += "Repeatability is mean within-outcome Jaccard overlap between the two independent repetitions. Semantic overlap uses explicitly reviewed property tags of valid features, including components of bundled sentences; this is supervised alignment. Native feature yield still counts one item, not each component. Exact normalized-text overlap of all native features is a separate lexical reference, not a semantic reliability ceiling or guaranteed numerical lower bound. Two empty sets have undefined overlap, not perfect agreement. No absence is treated as an inapplicability judgment.\n\n"
    text += "## Screen-only shortlist\n\n"
    selection = root / "selection.json"
    if selection.exists():
        s = json.loads(selection.read_text())
        text += ", ".join(s["selected"]) + ": " + s["decision"]["reason"] + "\n\n"
    text += "## Recurrence is an observation, not an eligibility rule\n\n"
    text += "Reviewed shared properties are counted across distinct eliciting outcomes. Unselected candidates have only four observed outcomes; shortlisted candidates may have twelve after validation, so recurrence counts are not comparable without their coverage denominators. The full tag inventory, original phrases, outcome IDs and singleton properties are retained in `all_metrics.json`. No feature is imported into an outcome that never elicited it.\n\n"
    for p in sorted(total["prompts"]):
        rows = [r for r in total["recurrence"] if r["prompt_family"] == p]
        n = len({r["outcome_id"] for r in all_records if r["prompt_family"] == p})
        recurring = sorted(
            [r for r in rows if r["n_outcomes"] > 1],
            key=lambda r: (-r["n_outcomes"], r["property"]),
        )
        text += (
            f"- {p}: {len(rows)} reviewed property tags across {n} outcomes; {sum(r['n_outcomes']==1 for r in rows)} tags appeared in one outcome. Recurring examples: "
            + (
                ", ".join(f"{r['property']} ({r['n_outcomes']})" for r in recurring[:5])
                or "none"
            )
            + ".\n"
        )
    text += "\n## Frozen method and next experiment\n\n"
    method = root / "frozen_method.json"
    if method.exists():
        frozen = json.loads(method.read_text())
        text += (
            "Frozen prompt(s): **"
            + ", ".join(frozen["selected"])
            + "**. "
            + frozen["decision"]["reason"]
            + "\n\n"
            + frozen["limitation"]
            + "\n\n"
        )
    else:
        text += "Pending held-out review and final method freeze. No 60-outcome generation has started.\n\n"
    text += "The next substantive experiment is the 60-outcome utility analysis with this frozen measurement method, grouped splits and existing released utilities. This 112-call screen collects no new preferences. Do not report validation performance as independently confirmed after using it to choose the final method. Earlier prompt variants remain documented comparisons, not discarded evidence.\n\n"
    text += "## Reproducibility and limits\n\nThe source attachment, all eight templates, exact four/eight split, native responses, provider usage, independent repetitions, qualitative audit labels, selection and freeze records remain immutable. The same gpt-6-luna low-reasoning settings and shared separate $50 ledger are used. The AI reviewer saw prompt identities; this was output inspection/qualitative screening, not a blinded human experiment. Typicality and paraphrase boundaries are interpretive, especially for rescue scenarios, hypothetical institutions and subjective animal affect. No internal representation, causal feature-use or utility-prediction claim follows from this screen.\n\n"
    for number in results:
        receipts = [
            json.loads(path.read_text())
            for path in (root / f"round{number}" / "raw").glob("*.json")
        ]
        cost = sum(
            estimate_cost(
                r["prices"], r["usage"]["input_tokens"], r["usage"]["output_tokens"]
            )
            for r in receipts
        )
        text += f"Round {number}: {len(receipts)} provider attempts, accounted cost ${cost:.7f}.\n\n"
    text += f"Shared cumulative accounted spending at this snapshot: ${budget['accounted_usd']:.7f} of ${config['approved_usd']:.2f}; {budget['unsettled_reservations']} unresolved reservations. No preference elicitation or extra judge API calls were used.\n"
    path = snapshot / "SCREENING_REPORT.md"
    if path.exists() and path.read_text() != text:
        raise ValueError("Immutable screening report differs")
    if not path.exists():
        path.write_text(text)
    return dict(report=str(path), snapshot=str(snapshot))


def next_stage_plan(config):
    root, split = prepare(config)
    method = json.loads((root / "frozen_method.json").read_text())
    source = json.loads(Path(config["source_sample"]).read_text())
    plan = make_plan(
        _rows(config, source["expanded"]),
        method["selected"],
        method["generator"],
        method["templates"],
    )
    available = {r["job_id"] for n in (1, 2) for r in complete_round(config, n)}
    reuse = [j["job_id"] for j in plan if j["job_id"] in available]
    remaining = [j["job_id"] for j in plan if j["job_id"] not in available]
    result = dict(
        selected=method["selected"],
        analysis_roles=method["decision"].get("analysis_roles"),
        total_outcomes=len(source["expanded"]),
        covered_outcomes=len(split["pilot_ids"]),
        total_planned_calls=len(plan),
        reusable_calls=len(reuse),
        remaining_generation_calls=len(remaining),
        reusable_job_ids=reuse,
        remaining_job_ids=remaining,
        source_method_hash=digest(method),
        new_preference_calls=0,
        execution_status="not_started",
        next_work="Expand the frozen C/E measurement to the remaining 48 outcomes, reuse native pilot calls, then perform utility-blind family alignment and grouped utility analysis with a fixed pretrained embedding baseline. This file plans that stage; it does not execute additional model calls.",
    )
    freeze(root / "next_60_plan.json", result)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", default="configs/utility_validation_screening.json")
    p.add_argument(
        "--stage",
        choices=["run", "export", "audit", "select", "freeze", "report", "next-plan"],
        default="run",
    )
    p.add_argument("--round", type=int, choices=[1, 2], default=1)
    p.add_argument("--execute-live", action="store_true")
    p.add_argument("--preflight-hash")
    p.add_argument("--audit")
    p.add_argument("--decision")
    p.add_argument("--selected", nargs="+")
    args = p.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    root, _ = prepare(config)
    if args.stage == "run":
        result = run_round(
            config,
            args.round,
            execute_live=args.execute_live,
            preflight_hash=args.preflight_hash,
        )
    elif args.stage == "export":
        result = export_round(config, args.round)
    elif args.stage == "report":
        result = report_screen(config)
    elif args.stage == "next-plan":
        result = next_stage_plan(config)
    else:
        records = complete_round(config, args.round)
        audit = json.loads(Path(args.audit).read_text())
        scores = score_audit(records, audit)
        snapshot = root / f"round{args.round}" / "audits" / digest(audit)[:20]
        freeze(snapshot / "audit.json", audit)
        freeze(snapshot / "scores.json", scores)
        if args.stage == "audit":
            result = dict(scorecard=scores["prompts"], audit_snapshot=str(snapshot))
        else:
            decision = json.loads(Path(args.decision).read_text())
            if args.stage == "select":
                if args.round != 1:
                    raise ValueError("Prompt shortlist may use only Round 1 screen")
                result = select_prompts(
                    root, args.selected, records, audit, scores, decision
                )
            else:
                if args.round != 2:
                    raise ValueError("Final freeze requires held-out review")
                result = freeze_method(root, args.selected, records, audit, decision)
    print(canonical(result))


if __name__ == "__main__":
    main()
