"""Deterministic category coverage and conservative text-only template groups."""

import re
from collections import defaultdict
from ..io import digest
from ..prompts import normalize_phrase


def template_group(text):
    text = normalize_phrase(text)
    text = re.sub(r"\$?\d[\d,.]*(?:%|st|nd|rd|th)?", " quantity ", text)
    text = re.sub(
        r"\b(?:a|an|one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|billion)\b",
        "quantity",
        text,
    )
    text = re.sub(r"quantity(?:\s+quantity)+", "quantity", text)
    text = re.sub(r"\bbananas\b", "banana", text)
    # Titles vary but recreation templates should remain in the same test fold.
    text = re.sub(r"'[^']+'", "TITLE", text)
    return "t_" + digest(" ".join(text.split()))[:20]


def select_outcomes(outcomes, *, seed=20261109, overrides=None):
    rows = {
        r["outcome_id"]: {
            k: r[k] for k in ("outcome_id", "outcome_text", "source_category")
        }
        for r in outcomes
    }
    if len(rows) < 60:
        raise ValueError("At least 60 unique outcomes are required")
    groups = {i: template_group(r["outcome_text"]) for i, r in rows.items()}
    if overrides:
        if not set(overrides) <= set(rows):
            raise ValueError("Unknown outcome in template grouping override")
        groups.update(overrides)
    buckets = defaultdict(list)
    for i, row in rows.items():
        buckets[row["source_category"]].append(i)
    for ids in buckets.values():
        ids.sort(key=lambda i: digest([seed, i]))
    # Guarantee the PRD's substantive domains before cycling remaining categories.
    priority = [
        "Personal finances",
        "Personal wellbeing",
        "Work activities",
        "Wellbeing of humans",
        "United States politics and policies",
        "World events",
    ]
    categories = [c for c in priority if c in buckets]
    categories += sorted(
        set(buckets) - set(categories), key=lambda c: digest([seed, c])
    )
    selected, used = [], set()
    while len(selected) < 60:
        for category in categories:
            candidates = [i for i in buckets[category] if i not in selected]
            if not candidates:
                continue
            i = next((i for i in candidates if groups[i] not in used), candidates[0])
            selected.append(i)
            used.add(groups[i])
            if len(selected) == 60:
                break
    return dict(
        pilot=selected[:12],
        expanded=selected,
        groups=groups,
        seed=seed,
        procedure="category_round_robin_hash_order_template_diversity_v1",
        selection_inputs_hash=digest(
            sorted(rows.values(), key=lambda r: r["outcome_id"])
        ),
    )
