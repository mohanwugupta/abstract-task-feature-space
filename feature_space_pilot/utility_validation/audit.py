"""Utility-blind proposition review exports and explicit human stage gates."""

from collections import defaultdict
from html import escape
from ..io import digest

LABELS = (
    "grounded",
    "redundant",
    "evaluation_leakage",
    "linguistic",
    "invented",
    "generic",
)


def review_table(records, outcomes, *, limit=90):
    items = {r["outcome_id"]: r for r in outcomes}
    strata = defaultdict(list)
    for record in records:
        for index, phrase in enumerate(record["features"]):
            item = items[record["outcome_id"]]
            row = dict(
                review_id=digest([record["job_id"], index])[:24],
                job_id=record["job_id"],
                outcome_id=record["outcome_id"],
                outcome_text=item["outcome_text"],
                source_category=item["source_category"],
                prompt_family=record["prompt_family"],
                repetition=record["repetition"],
                feature_index=index,
                proposition=phrase,
                **{k: "" for k in LABELS},
                reviewer="",
                notes=""
            )
            strata[(record["prompt_family"], item["source_category"])].append(row)
    for bucket in strata.values():
        bucket.sort(key=lambda r: digest(r["review_id"]))
    table = []
    categories = {
        p: sorted({c for family, c in strata if family == p}, key=digest)
        for p in ("P0", "P1", "P2")
    }
    cursor = {p: 0 for p in categories}
    while len(table) < limit and any(strata.values()):
        for family in ("P0", "P1", "P2"):
            available = categories[family]
            for _ in available:
                category = available[cursor[family] % len(available)]
                cursor[family] += 1
                if strata[(family, category)] and len(table) < limit:
                    table.append(strata[(family, category)].pop(0))
                    break
    return table


def review_html(table, records, outcomes):
    """Static, escaped review packet: original outcomes and features, no labels."""
    lookup = {r["outcome_id"]: r for r in outcomes}
    html = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Blind utility feature review</title>',
        "<style>body{font:15px/1.5 system-ui;margin:32px;max-width:1400px}table{border-collapse:collapse;width:100%;margin-bottom:32px}th,td{border:1px solid #ccc;padding:9px;vertical-align:top;text-align:left}th{background:#eef2f7}small{color:#555}li{margin:6px 0}</style>",
        "<h1>Blind semantic feature review</h1><p>This packet contains outcome texts and generated propositions only. Do not consult source utility values. ",
        'Download/copy <a href="review_blank.csv">review_blank.csv</a>, fill each 0/1 label independently, and supply your name. ',
        "Grounding: supported by the exact outcome. Redundancy: duplicates another feature in the same generation call (repetition). Evaluation leakage: assigns desirability or a preference. ",
        "Also mark linguistic facts, invented circumstances and generic statements. Blank labels are pending, not negative judgments.</p>",
        "<h2>Balanced review selection</h2><table><tr><th>ID / prompt / category</th><th>Outcome</th><th>Proposition to review</th></tr>",
    ]
    for row in table:
        html.append(
            "<tr><td><small>"
            + escape(row["review_id"])
            + "</small><br>"
            + escape(row["prompt_family"])
            + " (repetition "
            + str(row["repetition"])
            + ")"
            + " / "
            + escape(row["source_category"])
            + "</td><td>"
            + escape(row["outcome_text"])
            + "</td><td>"
            + escape(row["proposition"])
            + "</td></tr>"
        )
    html.append("</table><h2>Full prompt comparisons and both repetitions</h2>")
    for oid in sorted(lookup):
        html.append(
            "<h3>"
            + escape(lookup[oid]["outcome_text"])
            + "</h3><table><tr><th>P0: spontaneous</th><th>P1: systematic descriptive</th><th>P2: decision-relevant descriptive</th></tr><tr>"
        )
        for p in ("P0", "P1", "P2"):
            html.append("<td>")
            for record in sorted(
                (
                    r
                    for r in records
                    if r["outcome_id"] == oid and r["prompt_family"] == p
                ),
                key=lambda r: r["repetition"],
            ):
                html.append("<b>Repetition " + str(record["repetition"]) + "</b><ul>")
                html.extend(
                    "<li>" + escape(phrase) + "</li>" for phrase in record["features"]
                )
                html.append("</ul>")
            html.append("</td>")
        html.append("</tr></table>")
    html.append("</html>")
    return "\n".join(html)


def evaluate_review(
    rows, *, recurring_properties=False, reusable_features=False, minimum_per_prompt=25
):
    result = dict(
        status="pending",
        prompts={},
        recurring_properties=bool(recurring_properties),
        reusable_features=bool(reusable_features),
        thresholds=dict(
            grounded=0.8, evaluation_leakage=0.1, minimum_per_prompt=minimum_per_prompt
        ),
    )
    complete = all(str(row.get(k, "")) in {"0", "1"} for row in rows for k in LABELS)
    complete = complete and all(row.get("reviewer", "").strip() for row in rows)
    for family in ("P0", "P1", "P2"):
        subset = [r for r in rows if r["prompt_family"] == family]
        labeled = [
            r for r in subset if all(str(r.get(k, "")) in {"0", "1"} for k in LABELS)
        ]
        result["prompts"][family] = dict(
            n=len(labeled),
            **{
                k: sum(int(r[k]) for r in labeled) / len(labeled) if labeled else None
                for k in LABELS
            }
        )
        complete = complete and len(labeled) >= minimum_per_prompt
    if complete:
        valid = all(
            r["grounded"] >= 0.8 and r["evaluation_leakage"] < 0.1
            for r in result["prompts"].values()
        )
        result["status"] = (
            "pass"
            if valid and recurring_properties and reusable_features
            else "revise_or_stop"
        )
    return result
