"""Reuse sense-audited human alignment without changing any feature bank or judgment."""

import numpy as np

from ..collaborator.alignment import align_features
from ..collaborator.geometry import FAMILIES, discovery_vectors, human_vectors


def typed_correspondence(
    items, bank, generations, jobs, semantic, raw, *, replicates=3
):
    unavailable = dict(
        available=False,
        primary_recovery=None,
        reason="Verified published word-plus-type vectors and compatible semantic matching are required.",
        historical_inventory_recall_is_primary=False,
    )
    if raw is None or semantic is None:
        return unavailable
    lookup = {
        i["item_id"]: i for i in items if i.get("source_dataset") == "vinson_2008"
    }
    selected = []
    for row in semantic["inventory"]["items"]:
        if row["item_id"] not in lookup:
            raise ValueError("Matching target is not a typed benchmark concept")
        selected.append(lookup[row["item_id"]])
    if not selected:
        return unavailable
    human = human_vectors(selected, raw)
    normalized = discovery_vectors(
        selected,
        bank,
        generations,
        jobs,
        replicates=replicates,
        comparison_cap=semantic["inventory"]["comparison_cap"],
    )
    full = discovery_vectors(
        selected, bank, generations, jobs, replicates=replicates, comparison_cap=None
    )
    aligned = align_features(selected, human, normalized, semantic)
    coverage = {
        (r["item_id"], r["prompt_family"]): r["complete"]
        for r in normalized["generation_coverage"]
    }
    index = {iid: n for n, iid in enumerate(human["item_ids"])}
    recovery = []
    for score in aligned["concept_scores"]:
        iid, f = score["item_id"], score["prompt_family"]
        n = index[iid]
        reference = human["matrix"][n] > 0
        matched = (aligned["frequency"][f][n] > 0) & reference
        available = (
            coverage[iid, f]
            and score["unscored_units"] == 0
            and score["canonical_generation_units"] > 0
            and bool(reference.any())
        )
        recovery.append(
            dict(
                item_id=iid,
                prompt_family=f,
                group=(
                    "concrete objects"
                    if lookup[iid]["target_type"] == "object"
                    else "events/actions"
                ),
                reference_coordinates=int(reference.sum()),
                recovered_coordinates=int(matched.sum()),
                coordinate_recall=(
                    float(matched.sum() / reference.sum()) if available else None
                ),
                complete_generation_and_matching=available,
                interpretation="Fraction of positive published typed coordinates recovered under conservative supervised alignment; not truth precision.",
            )
        )
    common = {
        i["item_id"]
        for i in selected
        if all(
            next(
                r
                for r in recovery
                if r["item_id"] == i["item_id"] and r["prompt_family"] == f
            )["coordinate_recall"]
            is not None
            for f in FAMILIES
        )
    }
    primary = {}
    strata = []
    for f in FAMILIES:
        rows = [
            r for r in recovery if r["prompt_family"] == f and r["item_id"] in common
        ]
        primary[f] = dict(
            n_complete_items=len(rows),
            item_ids=sorted(common),
            mean_coordinate_recall=(
                float(np.mean([r["coordinate_recall"] for r in rows])) if rows else None
            ),
        )
        for group in ("events/actions", "concrete objects"):
            selected_rows = [r for r in rows if r["group"] == group]
            strata.append(
                dict(
                    group=group,
                    prompt_family=f,
                    n_complete_items=len(selected_rows),
                    item_ids=[r["item_id"] for r in selected_rows],
                    mean_coordinate_recall=(
                        float(np.mean([r["coordinate_recall"] for r in selected_rows]))
                        if selected_rows
                        else None
                    ),
                )
            )
    return dict(
        available=True,
        primary_recovery=primary,
        stratified_recovery=strata,
        coordinate_recovery=recovery,
        concept_scores=aligned["concept_scores"],
        family_cosine_summary=aligned["family_summary"],
        inventory_audit=aligned["inventory_audit"],
        mapping_audit=aligned["mapping_audit"],
        source_inventory_issues=sum(
            bool(r["missing_target_labels"] or r["unexpected_target_labels"])
            for r in aligned["inventory_audit"]
        ),
        human_feature_coordinates=len(human["feature_labels"]),
        concept_crosswalk=human["crosswalk"],
        generation_scope=[
            dict(
                prompt_family=f,
                full_output_units=int(full["frequency"][f].sum()),
                matched_protocol_units=int(normalized["frequency"][f].sum()),
                additional_unscored_units=int(
                    full["frequency"][f].sum() - normalized["frequency"][f].sum()
                ),
            )
            for f in FAMILIES
        ],
        comparison_cap=semantic["inventory"]["comparison_cap"],
        alignment_policy=aligned["policy"],
        historical_inventory_recall_is_primary=False,
        supervised=True,
        human_verified=False,
        limitation="Original grader exposure to other-sense labels cannot be undone offline. Those labels are filtered, not rejudged; additional full-output units remain unscored, not invalid. Zero-norm cosine is undefined.",
    )
