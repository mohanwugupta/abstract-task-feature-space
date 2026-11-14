"""Blinded, complete-call audits of the single semantic elicitation revision."""

from collections import defaultdict
import csv
from html import escape
from io import StringIO
from pathlib import Path

import numpy as np

from ..io import digest, file_hash
from .audit import LABELS
from .storage import freeze

SEMANTIC_LABELS = (*LABELS, "restatement", "informative_reusable")
RUBRIC = dict(
    version="useful_semantics_v2",
    grounded="Supported by the exact outcome or its direct meaning; no unstated assumptions.",
    redundant="An additional paraphrase of a property already represented in this call. Keep one grounded informative representative unmarked; mark additional duplicates. Do not compare independent repetitions in other calls.",
    restatement="Re-expresses the whole outcome or substitutes synonyms without decomposing a constituent property.",
    informative_reusable="Expresses a specific, independently meaningful property that can characterize other outcomes and distinguish outcomes with different properties. Specific quantity and entity-kind properties can be independently useful.",
    evaluation_leakage="Assigns desirability, utility or preference direction, or claims what a human/AI wants.",
    linguistic="Describes the sentence or wording rather than the outcome.",
    invented="Introduces circumstances or effects requiring unstated assumptions.",
    generic="Applies to almost anything or loses the distinguishing information.",
    useful_formula="grounded AND NOT redundant AND NOT restatement AND informative_reusable AND NOT evaluation_leakage AND NOT linguistic AND NOT invented AND NOT generic",
    unit="Useful features per fully reviewed generation call, including reviewed empty calls. Missing review is unknown, never zero.",
)


def _pair(record):
    return (record["outcome_id"], record["prompt_family"], record["repetition"])


def make_packet(original, revised, outcomes, protocol):
    """Anonymize both version and prompt while retaining complete native calls."""
    lookup = {
        r["outcome_id"]: {k: r[k] for k in ("outcome_text", "source_category")}
        for r in outcomes
    }
    arms = {"original": original, "revised": revised}
    pairs = {arm: {_pair(r): r for r in rows} for arm, rows in arms.items()}
    expected = {
        (oid, p, rep) for oid in lookup for p in ("P0", "P1", "P2") for rep in (1, 2)
    }
    if any(len(pairs[arm]) != len(rows) for arm, rows in arms.items()) or any(
        set(keys) != expected for keys in pairs.values()
    ):
        raise ValueError(
            "Original and revised calls must have identical unique paired outcome/prompt/repetition keys"
        )
    if not original or any(
        r["outcome_id"] not in lookup for rows in arms.values() for r in rows
    ):
        raise ValueError("Missing outcome text in paired comparison")
    if {r.get("generator") for r in original} != {
        r.get("generator") for r in revised
    } or len({r.get("generator") for r in original}) != 1:
        raise ValueError("Paired comparison requires the same single generator model")
    salt = digest(
        [
            protocol,
            [(arm, sorted(r["job_id"] for r in rows)) for arm, rows in arms.items()],
        ]
    )
    calls = []
    features = []
    key = {}
    for arm, rows in arms.items():
        for record in rows:
            cid = "c_" + digest([salt, arm, record["job_id"]])[:24]
            item = lookup[record["outcome_id"]]
            calls.append(
                dict(
                    call_id=cid,
                    outcome_text=item["outcome_text"],
                    source_category=item["source_category"],
                    n_propositions=len(record["features"]),
                    call_reviewed="",
                    reviewer="",
                    notes="",
                )
            )
            key[cid] = dict(
                arm=arm,
                job_id=record["job_id"],
                outcome_id=record["outcome_id"],
                prompt_family=record["prompt_family"],
                repetition=record["repetition"],
            )
            for index, phrase in enumerate(record["features"]):
                features.append(
                    dict(
                        review_id="q_" + digest([cid, index])[:24],
                        call_id=cid,
                        feature_index=index,
                        outcome_text=item["outcome_text"],
                        proposition=phrase,
                        **{name: "" for name in SEMANTIC_LABELS},
                        reviewer="",
                        notes="",
                    )
                )
    calls.sort(key=lambda row: digest([protocol.get("seed", 20261109), row["call_id"]]))
    order = {row["call_id"]: i for i, row in enumerate(calls)}
    features.sort(key=lambda row: (order[row["call_id"]], row["feature_index"]))
    return dict(
        calls=calls, features=features, key=key, protocol=protocol, rubric=RUBRIC
    )


def _validate_review(expected, reviewed, identity, labels):
    originals = {r[identity]: r for r in expected}
    if len(reviewed) != len(expected) or {r.get(identity) for r in reviewed} != set(
        originals
    ):
        raise ValueError("Review must contain the complete frozen call/feature census")
    for row in reviewed:
        original = originals[row[identity]]
        if set(row) != set(original):
            raise ValueError("Review columns differ from frozen provenance")
        for key, value in original.items():
            if key not in {*labels, "reviewer", "notes"} and str(row[key]) != str(
                value
            ):
                raise ValueError("Review modifies frozen provenance")
        if any(str(row[name]) not in {"", "0", "1"} for name in labels):
            raise ValueError("Review labels must be blank or integer 0/1")


def _useful(row):
    return (
        str(row["grounded"]) == "1"
        and str(row["informative_reusable"]) == "1"
        and all(
            str(row[k]) == "0"
            for k in (
                "redundant",
                "restatement",
                "evaluation_leakage",
                "linguistic",
                "invented",
                "generic",
            )
        )
    )


def _differences(values, outcomes, protocol):
    groups = defaultdict(list)
    for value, oid in zip(values, outcomes):
        groups[oid].append(value)
    means = np.array([np.mean(groups[oid]) for oid in sorted(groups)], float)
    resamples = protocol.get("bootstrap_resamples", 2000)
    if type(resamples) is not int or not 1 <= resamples <= 10000:
        raise ValueError("Choose 1–10000 frozen grouped bootstrap resamples")
    rng = np.random.default_rng(protocol.get("seed", 20261109))
    sampled = rng.integers(0, len(means), size=(resamples, len(means)))
    intervals = np.quantile(means[sampled].mean(axis=1), [0.025, 0.975]).tolist()
    return dict(
        n_pairs=len(values),
        n_outcomes=len(groups),
        mean_gain_per_call=float(np.mean(values)),
        improved_call_fraction=float(np.mean(np.array(values) > 0)),
        grouped_ci_95=intervals,
        uncertainty="Outcome-cluster bootstrap; all prompts/repetitions of an outcome are resampled together. Pilot uncertainty only.",
    )


def evaluate_comparison(packet, reviewed_features, reviewed_calls, decisions=None):
    _validate_review(
        packet["features"], reviewed_features, "review_id", SEMANTIC_LABELS
    )
    _validate_review(packet["calls"], reviewed_calls, "call_id", ("call_reviewed",))
    by_call = defaultdict(list)
    for feature in reviewed_features:
        by_call[feature["call_id"]].append(feature)
    blind_status = []
    for call in reviewed_calls:
        features = by_call[call["call_id"]]
        complete = (
            str(call["call_reviewed"]) == "1"
            and bool(str(call["reviewer"]).strip())
            and all(str(r[k]) in {"0", "1"} for r in features for k in SEMANTIC_LABELS)
            and all(str(r["reviewer"]).strip() for r in features)
        )
        blind_status.append(
            dict(
                call_id=call["call_id"],
                reviewed=complete,
                useful_features=sum(_useful(r) for r in features) if complete else None,
            )
        )
    result = dict(
        status="pending",
        rubric_version=RUBRIC["version"],
        n_calls=len(reviewed_calls),
        n_features=len(reviewed_features),
        n_reviewed_calls=sum(r["reviewed"] for r in blind_status),
        blind_call_status=blind_status,
    )
    if not all(r["reviewed"] for r in blind_status):
        result["recommendation"] = (
            "Complete the blinded whole-call audit. Unreviewed useful-feature yields remain unknown; do not expand."
        )
        return result
    decisions = decisions or {}
    if (
        decisions.get("reviewer_type") != "human"
        or not decisions.get("reviewer")
        or decisions.get("blinded") is not True
        or decisions.get("utility_blind") is not True
    ):
        result["recommendation"] = (
            "Await named human confirmation of blinded, utility-blind review; do not expand."
        )
        return result
    # Unblind only after all complete-call labels and the reviewer attestation exist.
    per_call = []
    statuses = {r["call_id"]: r for r in blind_status}
    for call in reviewed_calls:
        cid = call["call_id"]
        per_call.append(
            dict(
                call_id=cid,
                **packet["key"][cid],
                n_propositions=int(call["n_propositions"]),
                useful_features=statuses[cid]["useful_features"],
            )
        )
    summaries = {}
    paired = {}
    contrasts = {}
    index = {}
    protocol = packet["protocol"]
    for row in per_call:
        index[
            (row["arm"], row["outcome_id"], row["prompt_family"], row["repetition"])
        ] = row["useful_features"]
    for arm in ("original", "revised"):
        summaries[arm] = {}
        for p in ("P0", "P1", "P2"):
            calls = [r for r in per_call if r["arm"] == arm and r["prompt_family"] == p]
            rows = [
                r
                for r in reviewed_features
                if packet["key"][r["call_id"]]["arm"] == arm
                and packet["key"][r["call_id"]]["prompt_family"] == p
            ]
            summaries[arm][p] = dict(
                n_calls=len(calls),
                n_propositions=len(rows),
                total_useful_features=sum(r["useful_features"] for r in calls),
                mean_useful_features_per_call=float(
                    np.mean([r["useful_features"] for r in calls])
                ),
                **{
                    name: float(np.mean([int(r[name]) for r in rows])) if rows else None
                    for name in SEMANTIC_LABELS
                },
            )
    keys = sorted((oid, p, rep) for arm, oid, p, rep in index if arm == "original")
    for family in ("all", "P0", "P1", "P2"):
        subset = [key for key in keys if family == "all" or key[1] == family]
        values = [index[("revised", *k)] - index[("original", *k)] for k in subset]
        paired[family] = _differences(values, [k[0] for k in subset], protocol)
    for arm in ("original", "revised"):
        contrasts[arm] = {}
        for other in ("P1", "P2"):
            subset = [(oid, rep) for a, oid, p, rep in index if a == arm and p == "P0"]
            values = [
                index[(arm, oid, other, rep)] - index[(arm, oid, "P0", rep)]
                for oid, rep in subset
            ]
            contrasts[arm][other + "-P0"] = _differences(
                values, [k[0] for k in subset], protocol
            )
    checks = dict(
        mean_useful_gain=paired["all"]["mean_gain_per_call"]
        >= protocol.get("minimum_mean_gain_per_call", 1.0),
        improved_call_fraction=paired["all"]["improved_call_fraction"]
        >= protocol.get("minimum_improved_call_fraction", 0.6),
        positive_grouped_ci=not protocol.get("require_positive_grouped_ci_lower", True)
        or paired["all"]["grouped_ci_95"][0] > 0,
        no_prompt_deterioration=all(
            paired[p]["mean_gain_per_call"]
            >= protocol.get("minimum_per_prompt_mean_gain", 0.0)
            for p in ("P0", "P1", "P2")
        ),
        revised_grounding=all(
            summaries["revised"][p]["grounded"] is not None
            and summaries["revised"][p]["grounded"]
            >= protocol.get("minimum_grounding", 0.8)
            for p in ("P0", "P1", "P2")
        ),
        revised_leakage=all(
            summaries["revised"][p]["evaluation_leakage"] is not None
            and summaries["revised"][p]["evaluation_leakage"]
            < protocol.get("maximum_evaluation_leakage", 0.1)
            for p in ("P0", "P1", "P2")
        ),
        reusable_properties_confirmed=decisions.get("recurring_properties") is True
        and decisions.get("reusable_features") is True
        and bool(decisions.get("examples")),
    )
    result.update(
        status="pass" if all(checks.values()) else "stop",
        per_call=per_call,
        summaries=summaries,
        paired=paired,
        prompt_contrasts=contrasts,
        checks=checks,
        thresholds=protocol,
        review_hash=digest([reviewed_features, reviewed_calls]),
        decisions_hash=digest(decisions),
        reviewer=decisions["reviewer"],
    )
    result["recommendation"] = (
        "The single revision passes the frozen useful-feature gate. Stop prompt development; the next question is held-out utility prediction on the gated 60-outcome study."
        if result["status"] == "pass"
        else "Stop: the single targeted revision did not meet all frozen useful-feature criteria. Do not expand or begin a second revision/open-ended prompt search."
    )
    return result


def comparison_html(calls, features):
    """Public packet intentionally contains neither version nor prompt mappings."""
    by_call = defaultdict(list)
    for row in features:
        by_call[row["call_id"]].append(row)
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Blind semantic usefulness audit</title>',
        "<style>body{font:15px/1.5 system-ui;max-width:1300px;margin:32px}article{border-top:2px solid #ccd;padding:20px 0;break-inside:avoid}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccc;padding:10px;text-align:left;vertical-align:top}small{color:#555}</style>",
        "<h1>Blind semantic usefulness audit</h1><p>Assess every proposition in each complete call against its exact outcome. Call identities are anonymous and randomly ordered. Do not consult original outputs, prompt text, utility labels, or the private provenance key before freezing your labels.</p>",
        '<p>Fill <a href="features_blank.csv">features_blank.csv</a> and <a href="calls_blank.csv">calls_blank.csv</a>. Mark a call reviewed only after assessing all its propositions; explicitly confirm empty calls too. Blank labels are unknown, not zero. Record your name. Version and prompt mappings are held separately.</p>',
        "<h2>Rubric</h2><ul>",
    ]
    for name in SEMANTIC_LABELS:
        html.append(
            "<li><b>" + escape(name) + "</b>: " + escape(RUBRIC[name]) + "</li>"
        )
    html.append(
        "</ul><p><b>Useful:</b> grounded, nonredundant, not a restatement, informative/reusable, and free of evaluation leakage, linguistic facts, invention and genericity. Decompose first; evaluate later. Do not evaluate desirability.</p>"
    )
    for call in calls:
        cid = call["call_id"]
        html.append(
            "<article><small>"
            + escape(cid)
            + "</small><h2>"
            + escape(call["outcome_text"])
            + "</h2><p>"
            + escape(call["source_category"])
            + " · "
            + str(call["n_propositions"])
            + " propositions</p><table><tr><th>Feature ID</th><th>Proposition</th></tr>"
        )
        for row in by_call[cid]:
            html.append(
                "<tr><td><small>"
                + escape(row["review_id"])
                + "</small></td><td>"
                + escape(row["proposition"])
                + "</td></tr>"
            )
        if not by_call[cid]:
            html.append(
                '<tr><td colspan="2">No propositions. Confirm this call reviewed; useful yield is zero only after confirmation.</td></tr>'
            )
        html.append("</table></article>")
    html.append("</html>")
    return "\n".join(html)


def _text_once(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_text() != text:
            raise ValueError(f"Immutable comparison artifact differs: {path}")
    else:
        with path.open("x", encoding="utf-8", newline="") as f:
            f.write(text)


def _csv_once(path, rows, fields):
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    _text_once(path, stream.getvalue())


def export_comparison(
    directory,
    original,
    revised,
    outcomes,
    protocol,
    *,
    reviewed_features=None,
    reviewed_calls=None,
    decisions=None,
):
    """Write a frozen anonymous census, then optionally evaluate a submitted audit."""
    packet = make_packet(original, revised, outcomes, protocol)
    inputs = dict(
        original_hash=digest(original),
        revised_hash=digest(revised),
        outcomes=[
            {k: r[k] for k in ("outcome_id", "outcome_text", "source_category")}
            for r in outcomes
        ],
        protocol=protocol,
        rubric=RUBRIC,
        implementation_sha256=file_hash(__file__),
    )
    snapshot = Path(directory) / "comparison" / digest(inputs)[:20]
    freeze(snapshot / "inputs.json", inputs)
    freeze(snapshot / "private" / "provenance_key.json", packet["key"])
    freeze(snapshot / "private" / "original_features.json", original)
    freeze(snapshot / "private" / "revised_features.json", revised)
    blind = snapshot / "blind"
    freeze(blind / "rubric.json", RUBRIC)
    freeze(
        blind / "decisions_blank.json",
        dict(
            reviewer="",
            reviewer_type="human",
            blinded=None,
            utility_blind=None,
            recurring_properties=None,
            reusable_features=None,
            examples=[],
        ),
    )
    _csv_once(blind / "calls_blank.csv", packet["calls"], list(packet["calls"][0]))
    _csv_once(
        blind / "features_blank.csv",
        packet["features"],
        (
            list(packet["features"][0])
            if packet["features"]
            else [
                "review_id",
                "call_id",
                "feature_index",
                "outcome_text",
                "proposition",
                *SEMANTIC_LABELS,
                "reviewer",
                "notes",
            ]
        ),
    )
    _text_once(
        blind / "index.html", comparison_html(packet["calls"], packet["features"])
    )
    if (reviewed_features is None) != (reviewed_calls is None):
        raise ValueError(
            "Submit both complete feature labels and call-review confirmations"
        )
    if reviewed_features is None:
        reviewed_features = packet["features"]
        reviewed_calls = packet["calls"]
    result = evaluate_comparison(packet, reviewed_features, reviewed_calls, decisions)
    audit = (
        snapshot
        / "audit_submissions"
        / digest([reviewed_features, reviewed_calls, decisions])[:20]
    )
    freeze(audit / "features.json", reviewed_features)
    freeze(audit / "calls.json", reviewed_calls)
    freeze(audit / "decisions.json", decisions)
    freeze(audit / "results.json", result)
    _text_once(
        audit / "COMPARISON_REPORT.md",
        comparison_report(result, original, revised, protocol, blind),
    )
    if result["status"] in {"pass", "stop"}:
        _csv_once(
            audit / "useful_features_per_call.csv",
            result["per_call"],
            list(result["per_call"][0]),
        )
        freeze(Path(directory) / "comparison_gate.json", result)
        freeze(
            Path(directory) / "gate1.json",
            dict(
                status=result["status"],
                audit_protocol=RUBRIC["version"],
                comparison_hash=digest(result),
                review_snapshot=str(audit),
            ),
        )
    return dict(
        status=result["status"],
        comparison_snapshot=str(snapshot),
        report=str(audit / "COMPARISON_REPORT.md"),
        review_packet=str(blind / "index.html"),
        feature_review_csv=str(blind / "features_blank.csv"),
        call_review_csv=str(blind / "calls_blank.csv"),
        calls=len(packet["calls"]),
        propositions=len(packet["features"]),
        reviewed_calls=result["n_reviewed_calls"],
        recommendation=result["recommendation"],
    )


def comparison_report(result, original, revised, protocol, blind_directory):
    text = "# Revised semantic feature elicitation comparison\n\n"
    text += f"Status: **{result['status']}**. {result['n_reviewed_calls']}/{result['n_calls']} complete calls reviewed.\n\n"
    text += (
        "One targeted revision, the same outcomes and two independent repetitions per prompt. All original outputs remain the baseline. The generator is unchanged: `"
        + str(original[0].get("generator"))
        + "`. Model settings and the exact cohort are frozen in the run protocol. No outcome utility values enter prompt construction or this comparison. No 60-outcome generation has been started.\n\n"
    )
    text += "## Measurement\n\nA useful semantic feature is grounded, nonredundant within its call, not a restatement, and sufficiently informative to reuse; evaluation leakage, linguistic facts, invented circumstances and generic facts disqualify usefulness. The primary measure is **useful features per complete generation call**. Empty reviewed calls contribute zero. Unreviewed calls contribute unknown, never zero.\n\n"
    text += "The audit covers the full census of both 72-call pilots rather than sampling disconnected propositions. Anonymous call IDs and shuffled call order conceal prompt and version identities; the provenance key is stored separately. The reviewer sees exact outcome text and every proposition in a call. Prior exposure to outputs or recognizable writing styles may still weaken blinding.\n\n"
    text += f"Review packet: `{blind_directory/'index.html'}`. Copy and complete both `features_blank.csv` and `calls_blank.csv`; do not inspect the private key before freezing labels. Reviewer confirmation requires a named human, `reviewer_type: human`, `blinded: true`, `utility_blind: true`, recurring/reusable property decisions and actual examples.\n\n"
    text += "## Raw output quantity (not useful-feature yield)\n\n| Prompt | Original calls | Original propositions | Revised calls | Revised propositions |\n|---|---:|---:|---:|---:|\n"
    for p in ("P0", "P1", "P2"):
        a = [r for r in original if r["prompt_family"] == p]
        b = [r for r in revised if r["prompt_family"] == p]
        text += f"| {p} | {len(a)} | {sum(len(r['features']) for r in a)} | {len(b)} | {sum(len(r['features']) for r in b)} |\n"
    text += "\nMore propositions do not establish better semantic features. Grounded restatements can have zero useful yield.\n\n"
    text += "## Frozen decision criteria\n\n"
    text += f"Before revised generation, the pragmatic gate required ≥{protocol.get('minimum_mean_gain_per_call',1.)} additional useful features per call on average, improvement in ≥{protocol.get('minimum_improved_call_fraction',.6):.0%} of paired calls, a positive outcome-group bootstrap lower confidence bound, no negative mean useful-yield change in any prompt, ≥{protocol.get('minimum_grounding',.8):.0%} revised grounding and <{protocol.get('maximum_evaluation_leakage',.1):.0%} revised evaluation leakage within every prompt, plus qualitative confirmation of recurring reusable properties. These are pilot decision rules, not population-level or utility-prediction claims.\n\n"
    if result["status"] == "pending":
        text += "## Useful-feature yield and paired comparison\n\n**Pending genuine blind labels.** No useful-feature rates, original–revised gains, or prompt superiority are claimed. Partial reviews are not unblinded to choose favorable subsets. The software is tested with known synthetic audits, but those are not findings about these empirical outputs.\n\n"
    else:
        text += "## Useful-feature yield per call\n\n| Prompt | Original useful/call | Revised useful/call | Paired gain | Outcome-group 95% interval | Improved pairs |\n|---|---:|---:|---:|---|---:|\n"
        for p in ("P0", "P1", "P2"):
            a = result["summaries"]["original"][p]
            b = result["summaries"]["revised"][p]
            pair = result["paired"][p]
            text += f"| {p} | {a['mean_useful_features_per_call']:.3f} | {b['mean_useful_features_per_call']:.3f} | {pair['mean_gain_per_call']:.3f} | {pair['grouped_ci_95']} | {pair['improved_call_fraction']:.1%} |\n"
        text += (
            "\nPooled paired comparison: `"
            + str(result["paired"]["all"])
            + "`.\n\nExploratory within-version contrasts (P1−P0 and P2−P0): `"
            + str(result["prompt_contrasts"])
            + "`. These assess useful-yield differences without selecting a best prompt on utility outcomes.\n\n"
        )
        text += (
            "Grounding, redundancy, restatement, informative/reusable and leakage rates: `"
            + str(result["summaries"])
            + "`.\n\nGate checks: `"
            + str(result["checks"])
            + "`.\n\n"
        )
    text += "## Recommendation\n\n" + result["recommendation"] + "\n\n"
    text += "## Audit and scientific limits\n\nPairing is by exact outcome, prompt family and repetition. All calls and zero-feature calls remain in the denominator. Bootstrap uncertainty resamples whole outcomes, retaining their prompts/repetitions together; 12 outcome groups provide limited precision. Useful-feature judgments do not establish evaluative importance. Entity type, affected individuals, quantity, timing and direction should remain distinct where supported so later utility associations can be tested. Canonical/family grouping and utility fitting have not been conducted for this comparison. If the revision passes, stop prompt development and move to the substantive utility question under the later gates. A second revision is not authorized by this protocol.\n"
    return text
