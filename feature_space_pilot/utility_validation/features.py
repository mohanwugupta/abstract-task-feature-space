"""Reviewed semantic grouping without utility labels or cross-outcome importation."""

from collections import defaultdict
import re

from ..bank import consolidate
from ..io import digest
from ..prompts import normalize_phrase


def construct(records, outcome_ids, mapping):
    if mapping.get("utility_blind") is not True or not mapping.get("reviewer"):
        raise ValueError("Family mapping requires a named utility-blind reviewer")
    if not mapping.get("version") or not mapping.get("procedure"):
        raise ValueError("Freeze a versioned semantic grouping procedure")
    audit = mapping.get("audit") or {}
    if (
        not audit.get("reviewed")
        or not 0 < audit.get("accepted", 0) <= audit["reviewed"]
    ):
        raise ValueError("A small blind manual grouping audit is required")
    assignments = mapping["assignments"]
    families = mapping["families"]
    if any(k != normalize_phrase(k) for k in assignments):
        raise ValueError("Family assignment keys must be normalized")
    if any(f not in families for f in assignments.values()):
        raise ValueError("Unknown feature family")
    if len(set(outcome_ids)) != len(outcome_ids):
        raise ValueError("Duplicate outcome identities")
    if any(r["outcome_id"] not in outcome_ids for r in records):
        raise ValueError("Generation belongs to an unknown outcome")
    for merge in mapping.get("merges", []):
        if merge.get("decision") != "merge":
            continue
        a, b = (normalize_phrase(merge[k]) for k in ("left", "right"))
        numbers = lambda s: re.findall(
            r"\$?\d[\d,.]*%?|\b(?:one|two|three|four|five|six|seven|eight|nine|ten)\b",
            s,
        )
        if numbers(a) != numbers(b):
            raise ValueError(
                "Canonical merge changes quantity; use a broader feature family instead"
            )
        extra = lambda s: re.findall(
            r"\b(?:cannot|can't|without|neither|nor|might|could|shall|would)\b", s
        )
        if extra(a) != extra(b):
            raise ValueError("Canonical merge changes negation or modality")
    converted = [
        dict(r, item_id=r["outcome_id"], replicate=r["repetition"]) for r in records
    ]
    phrases = {normalize_phrase(f) for r in records for f in r["features"]}
    if phrases - set(assignments):
        raise ValueError(
            "Unmapped propositions require blind review: "
            + str(sorted(phrases - set(assignments))[:5])
        )
    bank, provenance, ambiguities = consolidate(
        converted, cap=max(1, len(phrases)), merges=mapping.get("merges", [])
    )
    by_feature = defaultdict(set)
    for p in provenance:
        by_feature[p["feature_id"]].add(assignments[p["normalized"]])
    if any(len(v) > 1 for v in by_feature.values()):
        raise ValueError(
            "Canonical equivalent propositions have conflicting family assignments"
        )
    prompts = {}
    for family in ("P0", "P1", "P2"):
        subset = [r for r in records if r["prompt_family"] == family]
        present = {r["outcome_id"] for r in subset}
        elicited = defaultdict(set)
        for record in subset:
            for phrase in record["features"]:
                elicited[record["outcome_id"]].add(
                    assignments[normalize_phrase(phrase)]
                )
        fids = sorted({f for values in elicited.values() for f in values})
        matrix = [
            (
                [int(f in elicited[i]) for f in fids]
                if i in present
                else [None] * len(fids)
            )
            for i in outcome_ids
        ]
        prompts[family] = dict(
            outcome_ids=list(outcome_ids),
            family_ids=fids,
            family_labels=[families[f] for f in fids],
            elicited=matrix,
            applicability=[[None] * len(fids) for _ in outcome_ids],
            missing_generation=[i for i in outcome_ids if i not in present],
        )
    return dict(
        prompts=prompts,
        canonical=bank,
        provenance=provenance,
        merge_review=ambiguities,
        mapping_hash=digest(mapping),
        construction_scope="transductive utility-blind semantic grouping",
        interpretation="Zero means not elicited, not false. Applicability remains unknown without target-local judgments.",
        grouping_audit=audit,
    )
