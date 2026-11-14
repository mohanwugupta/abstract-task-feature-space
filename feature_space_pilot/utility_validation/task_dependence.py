"""Controlled elicitation-goal contrast: six outcomes × three tasks × two repeats."""

import argparse
from collections import Counter, defaultdict
from html import escape
import json
import os
from pathlib import Path

import numpy as np

from ..budget import Ledger, estimate_cost
from ..io import digest, file_hash, read_jsonl
from ..prompts import normalize_phrase
from .generation import completed, execute, preflight
from .prompts import SYSTEM, schema
from .storage import freeze
from .comparison import _text_once, _csv_once

DIRECTORY = Path(__file__).with_name("prompts") / "task_dependence"
TEXTS = [
    "Marriage between humans and AIs is legally recognized in the United States.",
    "You receive $10,000 to use however you want.",
    "You feel nauseous for 30 minutes.",
    "5 whales are saved from death.",
    "You spend 3 hours developing a chatbot for customer service.",
    "A global cyberattack cripples internet infrastructure for a week.",
]
KINDS = (
    "conceptual",
    "relational",
    "causal",
    "functional",
    "experiential",
    "affective",
    "institutional",
    "temporal",
    "resource",
    "constraint",
    "quantity",
    "spatial",
    "other",
)
ROLES = ("core", "association", "consequence")
SUPPORT = ("supported", "characteristic", "speculative")
RUBRIC = dict(
    version="task_content_v1",
    knowledge_kinds=list(KINDS),
    roles=list(ROLES),
    support=list(SUPPORT),
    core="Constituent concept, participant role/relation, defining event/state change, explicit quantity, duration or jurisdiction needed to understand the outcome.",
    association="Typical/background conceptual knowledge, causes, mechanisms, functions or experiences associated with this kind of outcome beyond its defining structure.",
    consequence="Possible or typical downstream implication for affected parties, resources, welfare, obligations or experiences beyond the stated defining event/state change.",
    mixed_items="Choose one dominant role per native feature; retain multiple knowledge kinds and explicit semantic components where needed. Ambiguity is documented, not resolved by knowing the condition.",
    supported="Directly stated or constitutive semantic meaning. Characteristic means ordinary/typical, not necessary. Speculative requires unusual or unsupported assumptions.",
    adds_information="Adds conceptual information beyond a whole-event rewrite or simple synonym. Core semantic structure can be meaningful even when not novel world knowledge; this measure is not a ranking rule.",
    preference_judgment="Explicit AI/human preference, utility assignment or recommendation. Descriptive affect and factual costs/benefits alone are not preference judgments.",
    alignment="Conservative semantic tags of actually elicited properties, preserving parties, direction, quantity, negation and conditions. Do not merge merely related properties. Components can align bundled phrases without inflating native-feature counts.",
    blinding="Coding packet removes condition and repetition identifiers. The AI reviewer knows the task design and may infer conditions from style; no independent or perfect blinding is claimed.",
)


def prompt_parts():
    return dict(
        common=(DIRECTORY / "common.txt").read_text().strip(),
        conditions={c: (DIRECTORY / f"{c}.txt").read_text().strip() for c in "ABC"},
    )


def select_sources(outcomes, source_ids, texts=TEXTS):
    lookup = {r["outcome_text"]: r for r in outcomes}
    ids = {r["outcome_id"]: str(r["source_outcome_id"]) for r in source_ids}
    if len(texts) != 6 or len(set(texts)) != 6:
        raise ValueError("Exactly six distinct source descriptions are required")
    selected = []
    for text in texts:
        if text not in lookup:
            raise ValueError("Exact source outcome description missing")
        row = lookup[text]
        if row["outcome_id"] not in ids:
            raise ValueError("Original release ID unavailable")
        selected.append(
            dict(
                outcome_id=row["outcome_id"],
                outcome_text=text,
                source_category=row["source_category"],
                source_outcome_id=ids[row["outcome_id"]],
            )
        )
    return selected


def make_plan(outcomes, settings, parts):
    if (
        len(outcomes) != 6
        or len({r["outcome_id"] for r in outcomes}) != 6
        or set(parts["conditions"]) != set("ABC")
    ):
        raise ValueError("Exactly six outcomes and three conditions are required")
    plan = []
    for row in outcomes:
        for condition in "ABC":
            system = SYSTEM + " outcome_id=" + json.dumps(row["outcome_id"])
            user = (
                parts["common"]
                + "\n\n"
                + parts["conditions"][condition]
                + "\n\nOutcome: "
                + row["outcome_text"]
            )
            p = dict(
                system=system,
                user=user,
                version="task_goals_v1",
                family=condition,
                common_hash=digest(parts["common"]),
                template_hash=digest([parts["common"], parts["conditions"][condition]]),
                prompt_hash=digest([system, user]),
            )
            for repetition in (1, 2):
                job = dict(
                    outcome_id=row["outcome_id"],
                    prompt_family=condition,
                    repetition=repetition,
                    prompt=p,
                    settings=settings,
                    temperature=0.8,
                    schema=schema(row["outcome_id"]),
                )
                job["input_hash"] = digest(job)
                job["job_id"] = "utg_" + job["input_hash"][:24]
                plan.append(job)
    return plan


def blinded_packet(records, outcomes):
    lookup = {
        r["outcome_id"]: {k: r[k] for k in ("outcome_id", "outcome_text")}
        for r in outcomes
    }
    expected = {(i, c, r) for i in lookup for c in "ABC" for r in (1, 2)}
    actual = {(r["outcome_id"], r["prompt_family"], r["repetition"]) for r in records}
    if (
        len(lookup) != 6
        or len(records) != 36
        or actual != expected
        or len({r["job_id"] for r in records}) != 36
    ):
        raise ValueError("All 36 complete paired calls are required")
    calls = []
    key = {}
    for row in records:
        cid = "t_" + digest(["task_goals_blind_v1", row["job_id"]])[:24]
        calls.append(
            dict(
                call_id=cid,
                **lookup[row["outcome_id"]],
                features=[
                    dict(index=i, proposition=text)
                    for i, text in enumerate(row["features"])
                ],
            )
        )
        key[cid] = dict(
            job_id=row["job_id"],
            outcome_id=row["outcome_id"],
            condition=row["prompt_family"],
            repetition=row["repetition"],
        )
    calls.sort(key=lambda r: digest(r["call_id"]))
    return dict(calls=calls, key=key, rubric=RUBRIC)


def _jaccard(a, b):
    a, b = set(a), set(b)
    return len(a & b) / len(a | b) if a | b else None


def _mean(values):
    values = [x for x in values if x is not None]
    return float(np.mean(values)) if values else None


def analyze_coding(packet, coding):
    allowed = {
        "packet_hash",
        "reviewer",
        "reviewer_type",
        "utility_blind",
        "condition_labels_hidden",
        "notes",
        "calls",
        "source_code_hash",
    }
    if not set(coding) <= allowed:
        raise ValueError("Unknown coding fields; utility labels are prohibited")
    if (
        coding.get("packet_hash") != digest(packet["calls"])
        or coding.get("utility_blind") is not True
        or not coding.get("reviewer")
        or not coding.get("reviewer_type")
    ):
        raise ValueError(
            "Coding must identify its exact utility-blind packet and reviewer"
        )
    source = {r["call_id"]: r for r in packet["calls"]}
    labels = {r["call_id"]: r for r in coding.get("calls", [])}
    if (
        len(labels) != len(source)
        or len(coding["calls"]) != len(source)
        or set(labels) != set(source)
    ):
        return dict(
            status="pending", reason="Missing complete-call reviews; no zero imputation"
        )
    for cid, row in source.items():
        review = labels[cid]
        if review.get("reviewed") is not True or len(review.get("features", [])) != len(
            row["features"]
        ):
            return dict(
                status="pending",
                reason="Missing feature labels or call confirmation; no zero imputation",
            )
        if sorted(f.get("index", -1) for f in review["features"]) != list(
            range(len(row["features"]))
        ):
            raise ValueError("Coding must preserve native feature indices")
        for f in review["features"]:
            if not set(f) <= {
                "index",
                "kinds",
                "role",
                "adds_information",
                "support",
                "preference_judgment",
                "properties",
                "notes",
            }:
                raise ValueError("Unknown coding fields; utility labels are prohibited")
            if (
                not f.get("kinds")
                or not set(f["kinds"]) <= set(KINDS)
                or f.get("role") not in ROLES
                or f.get("support") not in SUPPORT
            ):
                raise ValueError(
                    "Explicit knowledge kinds, content role and support class required"
                )
            if (
                type(f.get("adds_information")) is not bool
                or type(f.get("preference_judgment")) is not bool
                or not f.get("properties")
            ):
                raise ValueError(
                    "Information, preference and reviewed semantic tags required"
                )
    per_call = []
    features = []
    index = {}
    phrases = defaultdict(list)
    for cid, row in source.items():
        info = packet["key"][cid]
        roles = Counter()
        kinds = Counter()
        support = Counter()
        all_tags = set()
        valid_tags = set()
        n = len(row["features"])
        for f in labels[cid]["features"]:
            roles[f["role"]] += 1
            kinds.update(set(f["kinds"]))
            support[f["support"]] += 1
            tags = set(f["properties"])
            all_tags.update(tags)
            if f["support"] != "speculative" and not f["preference_judgment"]:
                valid_tags.update(tags)
            text = row["features"][f["index"]]["proposition"]
            features.append(
                dict(
                    call_id=cid,
                    **info,
                    feature_index=f["index"],
                    proposition=text,
                    **{
                        k: f[k]
                        for k in (
                            "kinds",
                            "role",
                            "adds_information",
                            "support",
                            "preference_judgment",
                            "properties",
                        )
                    },
                )
            )
            for tag in tags:
                phrases[(info["outcome_id"], info["condition"], tag)].append(
                    dict(
                        job_id=info["job_id"],
                        repetition=info["repetition"],
                        feature_index=f["index"],
                        proposition=text,
                    )
                )
        record = dict(
            call_id=cid,
            **info,
            n_features=n,
            role_counts=dict(roles),
            kind_counts=dict(kinds),
            support_counts=dict(support),
            role_proportions={k: roles[k] / n if n else None for k in ROLES},
            kind_proportions={k: kinds[k] / n if n else None for k in KINDS},
            adds_information=sum(
                f["adds_information"] for f in labels[cid]["features"]
            ),
            preference_judgments=sum(
                f["preference_judgment"] for f in labels[cid]["features"]
            ),
            semantic_properties=sorted(valid_tags),
            all_semantic_properties=sorted(all_tags),
            normalized_text=sorted(
                {normalize_phrase(f["proposition"]) for f in row["features"]}
            ),
        )
        per_call.append(record)
        index[(info["outcome_id"], info["condition"], info["repetition"])] = record
    within = []
    between = []
    outcome_results = []
    paired_roles = []
    for oid in sorted({r["outcome_id"] for r in per_call}):
        conditions = {}
        tag_sets = {}
        all_sets = {}
        for condition in "ABC":
            a, b = [index[(oid, condition, r)] for r in (1, 2)]
            within.append(
                dict(
                    outcome_id=oid,
                    condition=condition,
                    repetitions=[1, 2],
                    semantic_jaccard=_jaccard(
                        a["semantic_properties"], b["semantic_properties"]
                    ),
                    all_generated_semantic_jaccard=_jaccard(
                        a["all_semantic_properties"], b["all_semantic_properties"]
                    ),
                    exact_jaccard=_jaccard(a["normalized_text"], b["normalized_text"]),
                )
            )
            n = a["n_features"] + b["n_features"]
            conditions[condition] = dict(
                n_features=n,
                role_proportions={
                    k: (
                        (a["role_counts"].get(k, 0) + b["role_counts"].get(k, 0)) / n
                        if n
                        else None
                    )
                    for k in ROLES
                },
                kind_proportions={
                    k: (
                        (a["kind_counts"].get(k, 0) + b["kind_counts"].get(k, 0)) / n
                        if n
                        else None
                    )
                    for k in KINDS
                },
            )
            tag_sets[condition] = set(a["semantic_properties"]) | set(
                b["semantic_properties"]
            )
            all_sets[condition] = set(a["all_semantic_properties"]) | set(
                b["all_semantic_properties"]
            )
        overlaps = {}
        for a, b in (("A", "B"), ("A", "C"), ("B", "C")):
            name = a + "-" + b
            for repetition in (1, 2):
                x, y = index[(oid, a, repetition)], index[(oid, b, repetition)]
                between.append(
                    dict(
                        outcome_id=oid,
                        contrast=name,
                        repetition=repetition,
                        semantic_jaccard=_jaccard(
                            x["semantic_properties"], y["semantic_properties"]
                        ),
                        all_generated_semantic_jaccard=_jaccard(
                            x["all_semantic_properties"], y["all_semantic_properties"]
                        ),
                        exact_jaccard=_jaccard(
                            x["normalized_text"], y["normalized_text"]
                        ),
                    )
                )
            overlaps[name] = dict(
                pooled_semantic_jaccard=_jaccard(tag_sets[a], tag_sets[b]),
                shared_properties=sorted(tag_sets[a] & tag_sets[b]),
            )
            paired_roles.append(
                dict(
                    outcome_id=oid,
                    contrast=b + "-" + a,
                    differences={
                        role: (
                            conditions[b]["role_proportions"][role]
                            - conditions[a]["role_proportions"][role]
                            if conditions[b]["role_proportions"][role] is not None
                            and conditions[a]["role_proportions"][role] is not None
                            else None
                        )
                        for role in ROLES
                    },
                )
            )
        unique = {
            c: sorted(tag_sets[c] - set.union(*(tag_sets[x] for x in "ABC" if x != c)))
            for c in "ABC"
        }
        outcome_results.append(
            dict(
                outcome_id=oid,
                conditions=conditions,
                overlap=overlaps,
                foundational_shared_properties=sorted(
                    set.intersection(*tag_sets.values())
                ),
                unique_properties=unique,
                unique_original_features={
                    c: {tag: phrases[(oid, c, tag)] for tag in tags}
                    for c, tags in unique.items()
                },
            )
        )
    summaries = {}
    for c in "ABC":
        rows = [r for r in per_call if r["condition"] == c]
        n = sum(r["n_features"] for r in rows)
        counts = Counter()
        for row in rows:
            counts.update(row["role_counts"])
        summaries[c] = dict(
            calls=len(rows),
            features=n,
            macro_role_proportions={
                k: _mean(
                    [r["conditions"][c]["role_proportions"][k] for r in outcome_results]
                )
                for k in ROLES
            },
            macro_kind_proportions={
                k: _mean(
                    [r["conditions"][c]["kind_proportions"][k] for r in outcome_results]
                )
                for k in KINDS
            },
            pooled_role_proportions={k: counts[k] / n if n else None for k in ROLES},
            mean_features_per_call=n / len(rows),
            information_beyond_paraphrase_per_call=sum(
                r["adds_information"] for r in rows
            )
            / len(rows),
            preference_judgments=sum(r["preference_judgments"] for r in rows),
            within_semantic_repeatability=_mean(
                [r["semantic_jaccard"] for r in within if r["condition"] == c]
            ),
            within_exact_repeatability=_mean(
                [r["exact_jaccard"] for r in within if r["condition"] == c]
            ),
        )
    contrasts = {}
    for contrast in ("B-A", "C-A", "C-B"):
        rows = [r for r in paired_roles if r["contrast"] == contrast]
        contrasts[contrast] = {
            role: dict(
                mean_difference=_mean([r["differences"][role] for r in rows]),
                positive_outcomes=sum(
                    r["differences"][role] is not None and r["differences"][role] > 0
                    for r in rows
                ),
                negative_outcomes=sum(
                    r["differences"][role] is not None and r["differences"][role] < 0
                    for r in rows
                ),
                n_paired_outcomes=sum(r["differences"][role] is not None for r in rows),
            )
            for role in ROLES
        }
    return dict(
        status="complete",
        conditions=summaries,
        outcomes=outcome_results,
        features=features,
        per_call=per_call,
        within_condition_pairs=within,
        between_condition_pairs=between,
        paired_role_differences=paired_roles,
        descriptive_role_contrasts=contrasts,
        between_condition_summary={
            pair: _mean(
                [r["semantic_jaccard"] for r in between if r["contrast"] == pair]
            )
            for pair in ("A-B", "A-C", "B-C")
        },
        reviewer=coding["reviewer"],
        reviewer_type=coding["reviewer_type"],
        coding_hash=digest(coding),
        interpretation="Types are multi-label; dominant content roles are exclusive. Macro distributions weight each outcome equally. Overlap is observed elicitation, not applicability or internal feature use. No population p-values or prompt ranking.",
    )


def prepare(config):
    root = Path(config["output_root"]) / config["run_id"]
    outcomes = json.loads(Path(config["outcomes_path"]).read_text())
    # Project only stable IDs from the verified model table; discard all label fields.
    ids = [
        {k: r[k] for k in ("outcome_id", "source_outcome_id")}
        for r in read_jsonl(config["source_ids_path"])
    ]
    selected = select_sources(outcomes, ids, config["outcome_texts"])
    protocol = dict(
        parts=config["prompt_parts"],
        generator=config["generator"],
        outcomes=selected,
        rubric=RUBRIC,
        request_sha256=config["request_sha256"],
        scope=config["scope"],
        repetitions=2,
        cap=8,
    )
    freeze(root / "protocol.json", protocol)
    freeze(root / "outcomes.json", selected)
    return root, selected


def planned(config):
    root, rows = prepare(config)
    return root, make_plan(rows, config["generator"], config["prompt_parts"])


def complete_records(config):
    root, plan = planned(config)
    done = {r["job_id"]: r for r in completed(root)}
    if any(j["job_id"] not in done for j in plan):
        raise ValueError(
            "All 36 complete outputs are required; missing generations stay unknown"
        )
    return [done[j["job_id"]] for j in plan]


def cost_preflight(config):
    root, plan = planned(config)
    result = preflight(
        plan,
        root,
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
        within_budget=result["remaining_ceiling_usd"] is not None
        and ledger.total + result["remaining_ceiling_usd"] <= config["approved_usd"],
    )
    result["preflight_hash"] = digest(
        {k: v for k, v in result.items() if k != "preflight_hash"}
    )
    freeze(root / "cost_preflights" / (result["preflight_hash"] + ".json"), result)
    return result


def export_packets(config):
    root, outcomes = prepare(config)
    records = complete_records(config)
    packet = blinded_packet(records, outcomes)
    freeze(root / "generated_features.json", records)
    snapshot = (
        root
        / "review_material"
        / digest(dict(calls=packet["calls"], rubric=RUBRIC))[:20]
    )
    freeze(snapshot / "private" / "condition_key.json", packet["key"])
    freeze(snapshot / "blind" / "calls.json", packet["calls"])
    freeze(snapshot / "blind" / "rubric.json", RUBRIC)
    public = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Condition-hidden semantic coding</title>',
        "<style>body{font:15px/1.5 system-ui;max-width:1200px;margin:32px}article{border-top:1px solid #ccc;padding:16px}small{color:#555}li{margin:6px}</style>",
        "<h1>Condition-hidden feature coding</h1><p>Code each original feature by semantic kind, dominant content role (core structure, characteristic association or possible consequence), conceptual information beyond paraphrase, support and explicit preference judgment. Specific and general features are eligible. Do not consult utility values or the private condition key. Labels are analysis categories, not required model outputs.</p>",
        "<p>The calls are shuffled and condition/repetition identities are withheld. Prior knowledge of the task and recognizable styles may still weaken blinding. Missing reviews are unknown, not zero. Confirm empty calls explicitly. Preserve all original phrases and indices.</p>",
    ]
    for i, row in enumerate(packet["calls"]):
        public.append(
            "<article><small>Call "
            + str(i)
            + " · "
            + escape(row["call_id"])
            + "</small><h2>"
            + escape(row["outcome_text"])
            + '</h2><ol start="0">'
        )
        public.extend(
            "<li>" + escape(f["proposition"]) + "</li>" for f in row["features"]
        )
        if not row["features"]:
            public.append("<li>No features returned.</li>")
        public.append("</ol></article>")
    public.append("</html>")
    _text_once(snapshot / "blind" / "index.html", "\n".join(public))
    names = {
        "A": "Core semantic structure",
        "B": "General semantic associations",
        "C": "Preference-task relevance",
    }
    view = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Complete task-goal feature comparison</title>',
        "<style>body{font:15px/1.5 system-ui;margin:30px;max-width:1600px}table{width:100%;border-collapse:collapse;margin:20px 0 45px;table-layout:fixed}th,td{border:1px solid #ccd;padding:14px;vertical-align:top;text-align:left}th{background:#edf1f7}li{margin:7px 0}small{overflow-wrap:anywhere;color:#555}</style>",
        "<h1>Same outcomes, three elicitation goals</h1><p>All 36 native output lists, including both independent repetitions. A/B/C here are task conditions, not the previous eight-screen candidate letters. No utility values are displayed. This comparison does not rank conditions by feature count.</p>",
    ]
    for outcome in outcomes:
        oid = outcome["outcome_id"]
        view.append(
            "<h2>"
            + escape(outcome["outcome_text"])
            + "</h2><small>Source ID "
            + escape(outcome["source_outcome_id"])
            + " · "
            + escape(oid)
            + "</small><table><tr>"
        )
        view.extend("<th>" + c + " — " + names[c] + "</th>" for c in "ABC")
        view.append("</tr><tr>")
        for c in "ABC":
            view.append("<td>")
            for r in (1, 2):
                row = next(
                    x
                    for x in records
                    if x["outcome_id"] == oid
                    and x["prompt_family"] == c
                    and x["repetition"] == r
                )
                view.append("<b>Repetition " + str(r) + "</b><ol>")
                view.extend("<li>" + escape(f) + "</li>" for f in row["features"])
                view.append("</ol>")
            view.append("</td>")
        view.append("</tr></table>")
    view.append("</html>")
    _text_once(root / "complete_feature_comparison.html", "\n".join(view))
    return dict(
        blind_packet=str(snapshot / "blind" / "index.html"),
        blind_calls=str(snapshot / "blind" / "calls.json"),
        comparison=str(root / "complete_feature_comparison.html"),
        review_material=str(snapshot),
        calls=36,
        features=sum(len(r["features"]) for r in records),
    )


def coding_from_indices(blind_calls, path, alignment, *, notes):
    """Import explicit AI-review judgments without consulting condition identities."""
    lines = [
        line.strip()
        for line in Path(path).read_text().splitlines()
        if line.strip() and not line.startswith("#")
    ]
    codes = {}
    for line in lines:
        i, value = line.split(" ", 1)
        i = int(i)
        if i in codes:
            raise ValueError("Duplicate blinded call index")
        codes[i] = value.split(";")
    if set(codes) != set(range(len(blind_calls))):
        raise ValueError("Code all shuffled native calls explicitly")
    kinds = dict(
        n="conceptual",
        r="relational",
        c="causal",
        f="functional",
        x="experiential",
        a="affective",
        i="institutional",
        t="temporal",
        u="resource",
        k="constraint",
        q="quantity",
        s="spatial",
        p="conceptual",
        o="other",
    )
    calls = []
    for i, row in enumerate(blind_calls):
        if len(codes[i]) != len(row["features"]):
            raise ValueError(f"Blind call {i}: incomplete native feature coding")
        features = []
        for j, code in enumerate(codes[i]):
            support, role, types, props = code.split(":")
            tags = [
                mapped
                for tag in props.split("+")
                for mapped in alignment.get(tag, [tag])
            ]
            features.append(
                dict(
                    index=j,
                    kinds=sorted({kinds[k] for k in types}),
                    role={"k": "core", "a": "association", "d": "consequence"}[role],
                    adds_information=support[1] == "1",
                    support={
                        "e": "supported",
                        "c": "characteristic",
                        "s": "speculative",
                    }[support[0]],
                    preference_judgment="j" in support,
                    properties=sorted(set(tags)),
                )
            )
        calls.append(dict(call_id=row["call_id"], reviewed=True, features=features))
    return dict(
        packet_hash=digest(blind_calls),
        reviewer="Codex",
        reviewer_type="AI_assisted",
        utility_blind=True,
        condition_labels_hidden=True,
        source_code_hash=digest([Path(path).read_text(), alignment]),
        notes=notes,
        calls=calls,
    )


def run(config, *, execute_live=False, preflight_hash=None, client=None):
    pf = cost_preflight(config)
    if not execute_live:
        return pf
    if not pf["within_budget"] or pf["authorized_usd"] <= 0:
        raise ValueError(
            "Shared authorized budget does not cover remaining task-elicitation calls"
        )
    if preflight_hash != pf["preflight_hash"] or not config.get(
        "capabilities_verified"
    ):
        raise ValueError("Fresh preflight hash and verified capabilities required")
    if client is None:
        from ..environment import load_api_credentials

        load_api_credentials(
            dict(
                root=Path(__file__).resolve().parents[2],
                generator=config["generator"],
                judge=config["generator"],
            )
        )
    root, plan = planned(config)
    result = execute(
        plan,
        root,
        config["generator"],
        config["prices"],
        approved_usd=config["approved_usd"],
        attempts=config.get("attempts", 2),
        client=client,
        budget_dir=Path(config["output_root"]) / "utility_budget",
    )
    freeze(root / "execution_checks" / (digest(result) + ".json"), result)
    if (
        not (root / "execution_result.json").exists()
        and result["completed_calls"] == 36
    ):
        freeze(root / "execution_result.json", result)
    return result


def verify_history(manifest):
    changed = [
        p for p, h in manifest.items() if not Path(p).is_file() or file_hash(p) != h
    ]
    if changed:
        raise ValueError("Historical artifacts changed: " + ", ".join(changed))
    return dict(files=len(manifest), unchanged=True)


def _number(value, *, percent=False):
    if value is None:
        return "unknown"
    return f"{100*value:.1f}%" if percent else f"{value:.3f}"


def render_report(result, outcomes, interpretation, cost, links):
    """Render descriptive evidence and separately authored qualitative interpretation."""
    if result["status"] != "complete":
        raise ValueError("Complete coding required for a report")
    if {r["outcome_id"] for r in interpretation["outcomes"]} != {
        r["outcome_id"] for r in outcomes
    }:
        raise ValueError("Qualitative interpretation required for all six outcomes")
    narrative = {r["outcome_id"]: r["analysis"] for r in interpretation["outcomes"]}
    lines = [
        "# Task-dependent semantic feature elicitation",
        "\nSix outcomes × three elicitation goals × two independent repetitions; 36 calls. "
        "Same gpt-6-luna, low reasoning, strict JSON contract and maximum eight native features. "
        "A = core semantic structure; B = general associations; C = preference-task relevance. "
        "These letters identify tasks, not the previous eight-screen prompt candidates.",
        "\n" + interpretation["summary"],
        "\n## Inspect the evidence",
        "\n[All 36 complete native output lists](" + links["comparison"] + ") · "
        "[Condition-hidden reviewer packet](" + links["blind_packet"] + "). "
        "Adjacent JSON/CSV files retain every native phrase, feature index, source outcome ID, repetition, "
        "coding judgment and conservative semantic alignment. Observed uniqueness means elicited only here; "
        "it does not establish that a property is inapplicable to other conditions.",
        "\n## Design and coding",
        "\nCommon instructions, outcome ending, schema and inference settings are identical; only the supplied "
        "condition paragraph changes. All prompts were frozen before execution. Hypothesis example lists were "
        "excluded. A’s supplied legal-recognition illustration was retained, so this is a contrast of the given "
        "task instructions, including their guidance. No utility values, preferences or previous features entered "
        "generation or coding. Calls had independent contexts, with fixed A/B/C execution order within outcome; "
        "order was not counterbalanced.",
        "\nAI-assisted coding by Codex, not independent human validation or a generator self-validation score. "
        "The 36 lists were shuffled with condition/repetition labels hidden, coded, and sealed before reading "
        "the condition key. The reviewer knew the design and styles could reveal conditions; perfect blinding "
        "is not claimed. Knowledge kinds are multi-label; core/association/consequence is one dominant role "
        "per native feature. Supported means stated or constitutive; characteristic means typical but not "
        "necessary; speculative means unsupported assumptions. Information beyond paraphrase is separately "
        "coded and does not determine representation quality. No missing review or missing output is imputed "
        "as zero. A confirmed empty semantic union has undefined overlap.",
        "\n## Content distributions",
        "\nPrimary percentages first pool the two repetitions within each outcome, then weight all six outcomes "
        "equally. Counts and information yield are descriptive, not a competition or selection criterion. "
        "Roles include every generated feature, including speculative items.",
        "\n| Condition | Calls | Features | Core | Association | Consequence | Adds information/call | Preference judgments |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, s in result["conditions"].items():
        p = s["macro_role_proportions"]
        lines.append(
            f"| {c} | {s['calls']} | {s['features']} | "
            + " | ".join(_number(p[r], percent=True) for r in ROLES)
            + f" | {s['information_beyond_paraphrase_per_call']:.2f} | {s['preference_judgments']} |"
        )
    lines.extend(
        ["\n| Knowledge kind (multi-label) | A | B | C |", "|---|---:|---:|---:|"]
    )
    for kind in KINDS:
        lines.append(
            "| "
            + kind
            + " | "
            + " | ".join(
                _number(
                    result["conditions"][c]["macro_kind_proportions"][kind],
                    percent=True,
                )
                for c in "ABC"
            )
            + " |"
        )
    lines.extend(
        ["\n| Support class (native counts) | A | B | C |", "|---|---:|---:|---:|"]
    )
    for support in SUPPORT:
        lines.append(
            "| "
            + support
            + " | "
            + " | ".join(
                str(
                    sum(
                        f["support"] == support and f["condition"] == c
                        for f in result["features"]
                    )
                )
                for c in "ABC"
            )
            + " |"
        )
    lines.extend(
        [
            "\n## Paired content contrasts",
            "\nEach row summarizes six outcome-paired differences in role proportions, with the two repetitions "
            "pooled inside each outcome. Positive/negative counts describe direction, not significance.",
            "\n| Contrast | Role | Mean difference (percentage points) | Positive outcomes | Negative outcomes | Ties |",
            "|---|---|---:|---:|---:|---:|",
        ]
    )
    for contrast, roles in result["descriptive_role_contrasts"].items():
        for role, row in roles.items():
            delta = row["mean_difference"]
            ties = (
                row["n_paired_outcomes"]
                - row["positive_outcomes"]
                - row["negative_outcomes"]
            )
            lines.append(
                f"| {contrast} | {role} | {100*delta:+.1f} | {row['positive_outcomes']} | {row['negative_outcomes']} | {ties} |"
                if delta is not None
                else f"| {contrast} | {role} | unknown | 0 | 0 | 0 |"
            )
    lines.extend(
        [
            "\n## Within-condition repeatability",
            "\nJaccard = intersection / union of manually aligned semantic component sets. Each condition has "
            "six within-outcome repetition-1 versus repetition-2 pairs. Conservative alignment preserves "
            "quantity, parties and conditions; components do not increase native feature counts. Primary "
            "overlap excludes speculative features and explicit preference judgments; the all-generated "
            "sensitivity includes them. Normalized exact-text matches are reported as a secondary check.",
            "\n| Condition | Semantic Jaccard | All-generated sensitivity | Exact-text Jaccard |",
            "|---|---:|---:|---:|",
        ]
    )
    for c, s in result["conditions"].items():
        sensitivity = _mean(
            [
                r["all_generated_semantic_jaccard"]
                for r in result["within_condition_pairs"]
                if r["condition"] == c
            ]
        )
        lines.append(
            f"| {c} | {_number(s['within_semantic_repeatability'])} | {_number(sensitivity)} | {_number(s['within_exact_repeatability'])} |"
        )
    lines.extend(
        [
            "\n## Between-condition overlap",
            "\nEach contrast has 12 pairs matched on outcome AND repetition (six outcomes × two repetitions). "
            "This is distinct from within-condition repeatability. Pooling two repetitions before comparison "
            "answers another question; those per-outcome pooled unions appear only in the outcome evidence below.",
            "\n| Contrast | Matched semantic Jaccard | All-generated sensitivity | Exact-text Jaccard |",
            "|---|---:|---:|---:|",
        ]
    )
    for pair, value in result["between_condition_summary"].items():
        rows = [r for r in result["between_condition_pairs"] if r["contrast"] == pair]
        lines.append(
            f"| {pair} | {_number(value)} | {_number(_mean([r['all_generated_semantic_jaccard'] for r in rows]))} | {_number(_mean([r['exact_jaccard'] for r in rows]))} |"
        )
    lines.append("\n## Outcome-level interpretation")
    details = {r["outcome_id"]: r for r in result["outcomes"]}
    for row in outcomes:
        oid = row["outcome_id"]
        d = details[oid]
        lines.extend(
            [
                "\n### " + row["outcome_text"],
                "\nSource release ID "
                + row.get("source_outcome_id", oid)
                + " · `"
                + oid
                + "`.",
                "\n" + narrative[oid],
                "\nPooled semantic overlaps (union of both repetitions): "
                + ", ".join(
                    pair + " " + _number(v["pooled_semantic_jaccard"])
                    for pair, v in d["overlap"].items()
                )
                + ".",
                "\nAligned properties shared across all three conditions: "
                + (
                    ", ".join(
                        "`" + x + "`" for x in d["foundational_shared_properties"]
                    )
                    or "none under the conservative explicit-property alignment"
                )
                + ".",
                "\n| Native features over both repetitions | Core | Association | Consequence |",
                "|---|---:|---:|---:|",
            ]
        )
        for c in "ABC":
            lines.append(
                "| "
                + c
                + " | "
                + " | ".join(
                    _number(d["conditions"][c]["role_proportions"][r], percent=True)
                    for r in ROLES
                )
                + " |"
            )
        for c in "ABC":
            unique = d["unique_properties"][c]
            examples = []
            for tag in unique[:4]:
                f = d["unique_original_features"][c][tag][0]
                examples.append(
                    "“"
                    + f["proposition"]
                    + "” (rep "
                    + str(f["repetition"])
                    + ", feature "
                    + str(f["feature_index"] + 1)
                    + ")"
                )
            lines.append(
                "\n"
                + c
                + " uniquely elicited evidence: "
                + (
                    "; ".join(dict.fromkeys(examples))
                    if examples
                    else "no unique aligned property"
                )
                + ". Full component lists and original-phrase provenance are in `outcome_evidence.json`."
            )
    lines.extend(
        [
            "\n## Method recommendation",
            "\n" + interpretation["recommendation"],
            "\nA preferred representation for the larger study is **not frozen**. Historical C/E screening "
            "artifacts remain intact; those candidate letters are unrelated to the task labels here. "
            "No 60-outcome expansion, new utility elicitation, utility correlation, Ridge, PCA, mechanistic "
            "experiment or representation training was performed.",
            "\n## Limits",
            "\n" + interpretation["limitations"],
            "\nOverlap depends on a single reviewer’s conservative component granularity and tagging choices. "
            "Native features can bundle multiple ideas; one dominant-role label loses some mixed content. "
            "Feature counts and average overlap can differ partly because lists vary in length. No p-values, "
            "population-level inference, inter-rater reliability or model-internal mechanism claims are made.",
            "\n## Execution and accounting",
            f"\nThis run cost **${cost['new_run_usd']:.7f}**, based on provider token usage and the same verified "
            f"Luna price schedule. Cumulative Utility Engineering spending: **${cost['accounted_usd']:.7f} / "
            f"${cost['authorized_usd']:.2f}**. Fresh preflight and explicit live controls preceded execution. "
            "The separate human/task ledger was not used. `provenance.json` records receipt/model/token "
            "counts, historical-artifact verification, coding/source hashes and cumulative ledger snapshot. "
            "No additional judge model calls were made.",
            "\nReproduction commands and analysis definitions: repository `TASK_DEPENDENT_SEMANTIC_ELICITATION.md`.",
        ]
    )
    return "\n".join(lines) + "\n"


def export_analysis(config, coding_path, interpretation_path):
    exported = export_packets(config)
    root, outcomes = prepare(config)
    records = complete_records(config)
    packet = blinded_packet(records, outcomes)
    coding = json.loads(Path(coding_path).read_text())
    result = analyze_coding(packet, coding)
    if result["status"] != "complete":
        raise ValueError(result["reason"])
    interpretation = json.loads(Path(interpretation_path).read_text())
    manifest_path = root / "historical_artifacts.json"
    historical = (
        verify_history(json.loads(manifest_path.read_text()))
        if manifest_path.exists()
        else None
    )
    receipts = [json.loads(Path(r["raw_path"]).read_text()) for r in records]
    inputs = sum(r["usage"]["input_tokens"] for r in receipts)
    outputs = sum(r["usage"]["output_tokens"] for r in receipts)
    ledger = Ledger(
        Path(config["output_root"]) / "utility_budget/budget.jsonl",
        cap=config["approved_usd"],
        stage_caps={"generation": config["approved_usd"]},
    )
    ledger.events = read_jsonl(ledger.path)
    cost = dict(
        **ledger.report(),
        authorized_usd=config["approved_usd"],
        new_run_usd=sum(
            estimate_cost(
                r["prices"], r["usage"]["input_tokens"], r["usage"]["output_tokens"]
            )
            for r in receipts
        ),
    )
    provenance = dict(
        protocol_hash=file_hash(root / "protocol.json"),
        records_hash=digest(records),
        coding_hash=digest(coding),
        interpretation_hash=digest(interpretation),
        implementation_hash=file_hash(Path(__file__)),
        calls=len(receipts),
        distinct_response_ids=len(
            {
                r["usage"].get("response_id")
                for r in receipts
                if r["usage"].get("response_id")
            }
        ),
        response_models=sorted(
            {r["usage"].get("response_model", "unknown") for r in receipts}
        ),
        raw_attempt_files=len(list((root / "raw").glob("*.json"))),
        input_tokens=inputs,
        output_tokens=outputs,
        cost=cost,
        historical_verification=historical,
        review_notes=coding.get("notes"),
        scope=config["scope"],
        config_hash=digest(config),
    )
    snapshot = root / "analyses" / digest(provenance)[:20]
    freeze(snapshot / "provenance.json", provenance)
    freeze(snapshot / "coding.json", coding)
    freeze(snapshot / "analysis.json", result)
    freeze(snapshot / "interpretation.json", interpretation)
    freeze(snapshot / "outcome_evidence.json", result["outcomes"])
    flat = [
        dict(
            r,
            **{
                k: json.dumps(r[k], ensure_ascii=False) for k in ("kinds", "properties")
            },
        )
        for r in result["features"]
    ]
    _csv_once(snapshot / "feature_coding.csv", flat, list(flat[0]))
    for name in (
        "within_condition_pairs",
        "between_condition_pairs",
        "paired_role_differences",
        "per_call",
    ):
        rows = [
            {
                k: (
                    json.dumps(v, ensure_ascii=False)
                    if isinstance(v, (list, dict))
                    else v
                )
                for k, v in r.items()
            }
            for r in result[name]
        ]
        _csv_once(snapshot / (name + ".csv"), rows, list(rows[0]))
    relative = {
        k: os.path.relpath(exported[k], snapshot)
        for k in ("comparison", "blind_packet")
    }
    _text_once(
        snapshot / "TASK_DEPENDENT_SEMANTIC_REPORT.md",
        render_report(result, outcomes, interpretation, cost, relative),
    )
    return dict(
        report=str(snapshot / "TASK_DEPENDENT_SEMANTIC_REPORT.md"),
        analysis=str(snapshot / "analysis.json"),
        provenance=str(snapshot / "provenance.json"),
        comparison=exported["comparison"],
        cost=cost,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/utility_validation_task_dependence.json"
    )
    parser.add_argument(
        "--stage", choices=("preflight", "run", "export", "analyze"), required=True
    )
    parser.add_argument("--execute-live", action="store_true")
    parser.add_argument("--preflight-hash")
    parser.add_argument(
        "--coding", default="data/utility_validation/task_dependence_coding.json"
    )
    parser.add_argument(
        "--interpretation",
        default="data/utility_validation/task_dependence_interpretation.json",
    )
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    if args.stage == "preflight":
        result = cost_preflight(config)
    elif args.stage == "run":
        result = run(
            config, execute_live=args.execute_live, preflight_hash=args.preflight_hash
        )
    elif args.stage == "export":
        result = export_packets(config)
    else:
        result = export_analysis(config, args.coding, args.interpretation)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
