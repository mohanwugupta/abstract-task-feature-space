"""Read-only analysis of the separately authorized 60-outcome distribution sample."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re

import numpy as np

from ..io import digest, file_hash
from .analysis import cross_validate
from .feature_preference_validation import (
    construct_matrix,
    matrix_audit,
    join_utilities,
    observed_graph,
    triads,
    correlations,
    evaluate_representation,
    _outer_folds,
    _enrich_fit,
    _split_fit,
    separated_holdout_pairs,
    pairwise_agreement,
    _write_table,
    _read,
    _fmt,
    verify_preservation,
    verify_source_tables,
)
from .comparison import _text_once
from .storage import freeze

RULE_PATH = Path("data/utility_validation/distribution_family_rules.json")


def family_labels(proposition, rules=None):
    rules = rules or _read(RULE_PATH)
    text = proposition.lower()
    # No affirmative family is inferred from negated/conditional propositions.
    if re.search(
        r"\b(?:not|never|without|neither|nor|no longer|unless|if)\b|n't", text
    ):
        return []
    modality = (
        "possible"
        if re.search(
            r"\b(?:may|might|could|would|can|often|typically|usually|potential|likely)\b",
            text,
        )
        else "asserted"
    )
    return [
        modality + ":" + r["id"]
        for r in rules["rules"]
        if re.search(r["pattern"], text)
        and not (r.get("exclude") and re.search(r["exclude"], text))
    ]


def build_packet(records, ids, rules=None):
    rules = rules or _read(RULE_PATH)
    native = []
    for r in records:
        native.append(
            dict(
                job_id=r["job_id"],
                outcome_id=r["outcome_id"],
                repetition=r["repetition"],
                provenance={
                    k: r[k]
                    for k in ("raw_path", "prompt_version", "generator")
                    if k in r
                },
                features=[
                    dict(
                        index=i,
                        proposition=p,
                        properties=[],
                        kinds=[],
                        valid=True,
                        support="native_unadjudicated",
                    )
                    for i, p in enumerate(r["features"])
                ],
            )
        )
    exact = construct_matrix(native, ids, mode="exact")
    for r in native:
        for f in r["features"]:
            f["properties"] = family_labels(f["proposition"], rules)
    family = construct_matrix(native, ids, mode="semantic")
    return dict(
        exact=exact,
        broad_families=family,
        rules=rules,
        note="Literal native propositions primary; broad semantic families are a separately audited sensitivity, not exact equivalences or inferred applicability.",
    )


def validation_groups(outcomes):
    # Conservative safeguard: variable titles, authors, species and religious groups
    # can evade the historical lexical template detector. Keep whole categories out.
    return [r["source_category"] for r in outcomes]


def run(root, *, resamples=499, permutations=99, seed=20261110):
    root = Path(root)
    sample = _read(root / "sample_manifest.json")
    records = _read(root / "generated_features.json")
    ids = [r["outcome_id"] for r in sample["outcomes"]]
    if len(records) != 2 * len(ids) or len(
        {(r["outcome_id"], r["repetition"]) for r in records}
    ) != len(records):
        raise ValueError("Complete distinct paired generations required")
    rules = _read(RULE_PATH)
    source = Path("artifacts/utility_validation/reconstruction_v1")
    source_hashes = verify_source_tables(source)
    from .generation import completed

    verified = {
        r["job_id"]: r
        for directory in {Path(r["raw_path"]).parent.parent for r in records}
        for r in completed(directory)
    }
    if any(verified.get(r["job_id"]) != r for r in records):
        raise ValueError("Native export differs from immutable provider receipts")
    source_hashes.update(
        {r["raw_path"]: file_hash(Path(r["raw_path"])) for r in records}
    )
    source_hashes[str(root / "protocol.json")] = file_hash(root / "protocol.json")
    packet = build_packet(records, ids, rules)
    groups = validation_groups(sample["outcomes"])
    packet["validation_groups"] = dict(zip(ids, groups))
    input_hash = digest(
        dict(
            records=records,
            sample=sample,
            rules=rules,
            implementation=file_hash(Path(__file__)),
            shared_implementation=file_hash(
                Path(__file__).with_name("feature_preference_validation.py")
            ),
            seed=seed,
            resamples=resamples,
            permutations=permutations,
            source_hashes=source_hashes,
        )
    )
    folder = root / "preference_analysis" / input_hash[:20]
    # Seal utility-free representations and matching evidence before loading targets.
    freeze(folder / "feature_packet.json", packet)
    freeze(
        folder / "representation_freeze.json",
        dict(
            packet_hash=digest(packet),
            rules_hash=file_hash(RULE_PATH),
            stage="Before expanded target fitting",
            review="Rule matching is a broad AI-assisted operationalization, not independent human validation; exact native propositions remain separate. Reviewer has seen earlier12 results; no expanded target values used to define rules.",
        ),
    )
    utilities = _read(source / "utilities.json")
    pairs = _read(source / "pairwise.json")
    y = np.array(join_utilities(ids, utilities))
    audits = {
        mode: matrix_audit(p["frequency"], p["feature_ids"])
        for mode, p in packet.items()
        if mode in ("exact", "broad_families")
    }
    fitted = {}
    assoc = []
    for mode in ("exact", "broad_families"):
        p = packet[mode]
        x = np.array(p["frequency"], float)
        print("Analyzing expanded " + mode, flush=True)
        rows = correlations(
            x, y, groups, p["feature_ids"], resamples=resamples, seed=seed
        )
        for row in rows:
            row.update(
                projection=mode,
                eliciting_outcomes=[
                    ids[i]
                    for i in range(len(ids))
                    if x[i, p["feature_ids"].index(row["family_id"])] > 0
                ],
                supporting_propositions=[
                    r
                    for r in p["provenance"]
                    if row["family_id"] in r["encoded_properties"]
                ],
            )
        assoc += rows
        fitted[mode] = evaluate_representation(
            x,
            y,
            groups,
            minimum_count=2,
            permutations=permutations if mode == "broad_families" else 0,
            seed=seed,
        )
        if fitted[mode]["status"] == "available":
            fitted[mode + "_binary"] = evaluate_representation(
                np.array(p["binary"], float),
                y,
                groups,
                minimum_count=2,
                permutations=0,
                seed=seed,
            )
    quantity = np.array(packet["exact"]["quantity"])[:, None]
    folds = _outer_folds(groups)
    fitted["training_mean"] = dict(
        status="available",
        **_enrich_fit(
            cross_validate(quantity, y, groups, folds, mean_baseline=True), quantity, y
        ),
    )
    fitted["feature_quantity"] = dict(
        status="available",
        **_enrich_fit(
            cross_validate(quantity, y, groups, folds, minimum_count=0), quantity, y
        ),
    )
    fitted["all_MiniLM"] = dict(
        status="unavailable",
        reason="No authentic verified local all-MiniLM-L6-v2 outcome export.",
    )
    graph = observed_graph(pairs, ids)
    graph["triads"] = triads(graph["edges"], ids)
    preds = []
    coefs = []
    contributions = []
    pair_rows = []
    summary = []
    for mode, fit in fitted.items():
        row = dict(projection=mode, status=fit["status"], reason=fit.get("reason"))
        if fit["status"] == "available":
            row.update(fit["metrics"])
            row["mae_difference_from_mean"] = (
                fit["metrics"]["mae"] - fitted["training_mean"]["metrics"]["mae"]
            )
            row["permutation_mae_reference"] = fit.get("row_permutation_mae_reference")
            base = mode.replace("_binary", "")
            p = packet.get(base)
            x = (
                np.array(
                    p["binary" if mode.endswith("_binary") else "frequency"], float
                )
                if p
                else quantity
            )
            names = p["feature_ids"] if p else ["native_feature_quantity"]
            for i, oid in enumerate(ids):
                preds.append(
                    dict(
                        projection=mode,
                        outcome_id=oid,
                        utility=float(y[i]),
                        prediction=fit["predictions"][i],
                        residual=float(y[i] - fit["predictions"][i]),
                        absolute_error=float(abs(y[i] - fit["predictions"][i])),
                        mean_absolute_error=float(
                            abs(y[i] - fitted["training_mean"]["predictions"][i])
                        ),
                    )
                )
            for fold in fit["folds"]:
                m = fold["model"]
                if "weights" not in m:
                    continue
                for j, fid in enumerate(names):
                    coefs.append(
                        dict(
                            projection=mode,
                            fold=fold["fold"],
                            feature_id=fid,
                            active=m["active"][j],
                            raw_weight=m["weights"][j] / m["scale"][j],
                            standardized_weight=m["weights"][j],
                            alpha=m["alpha"],
                            training_rank=fold["training_rank"],
                            effective_degrees_of_freedom=fold[
                                "effective_degrees_of_freedom"
                            ],
                        )
                    )
                for i in fold["test"]:
                    for j, fid in enumerate(names):
                        if m["weights"][j]:
                            contributions.append(
                                dict(
                                    projection=mode,
                                    outcome_id=ids[i],
                                    feature_id=fid,
                                    value=float(x[i, j]),
                                    intercept=m["intercept"],
                                    centered_contribution=float(
                                        (x[i, j] - m["mean"][j])
                                        / m["scale"][j]
                                        * m["weights"][j]
                                    ),
                                )
                            )
            for e in pairwise_agreement(
                graph["edges"], dict(zip(ids, fit["predictions"]))
            ):
                pair_rows.append(
                    dict(
                        projection=mode,
                        evaluation="descriptive_OOF_reconstruction",
                        **e,
                    )
                )
            for edge in separated_holdout_pairs(pairs, ids):
                excluded = {
                    groups[ids.index(edge["outcome_a"])],
                    groups[ids.index(edge["outcome_b"])],
                }
                train = [i for i, g in enumerate(groups) if g not in excluded]
                test = [i for i, g in enumerate(groups) if g in excluded]
                hp = (
                    [float(y[train].mean())] * len(test)
                    if mode == "training_mean"
                    else _split_fit(x, y, groups, train, test, 2 if p else 0)[
                        "predictions"
                    ]
                )
                for e in pairwise_agreement(
                    [edge], {ids[i]: v for i, v in zip(test, hp)}
                ):
                    pair_rows.append(
                        dict(
                            projection=mode,
                            evaluation="released_holdout_joint_endpoint_exclusion",
                            training_outcomes=[ids[i] for i in train],
                            **e,
                        )
                    )
        summary.append(row)
    # Actual observed triads compared against available OOF scalar scores; scalar cycles are not validation.
    observed_triads = []
    for mode, fit in fitted.items():
        if fit["status"] != "available":
            continue
        predicted = dict(zip(ids, fit["predictions"]))
        for triple in graph["triads"]["triads"]:
            edges = []
            for e in triple["edges"]:
                direction = int(np.sign(predicted[e["a"]] - predicted[e["b"]]))
                actual = int(np.sign(e["probability_a"] - 0.5))
                edges.append(
                    dict(
                        **e,
                        predicted_direction=direction,
                        correct=(
                            bool(direction == actual) if direction and actual else None
                        ),
                    )
                )
            observed_triads.append(
                dict(
                    projection=mode,
                    outcomes=triple["outcomes"],
                    observed_cycle=triple["cycle"],
                    observed_tie=triple["has_tie"],
                    predicted_ranking=sorted(
                        triple["outcomes"], key=lambda i: (-predicted[i], i)
                    ),
                    edges=edges,
                    all_three_agree=all(e["correct"] is True for e in edges),
                )
            )
    freeze(
        folder / "analysis.json",
        dict(
            audits=audits,
            fits=fitted,
            graph=graph,
            associations=assoc,
            observed_triads=observed_triads,
        ),
    )
    freeze(
        folder / "manifest.json",
        dict(
            input_hash=input_hash,
            empirical=True,
            seed=seed,
            association_resamples=resamples,
            row_permutations=permutations,
            source_hashes=source_hashes,
            generation_record_hash=digest(records),
            validation_groups=dict(zip(ids, groups)),
            grouping_procedure="Conservative whole-source-category holdout; related titles, authors, species and demographic templates cannot cross folds.",
            sample_hash=digest(sample),
            family_rules_hash=file_hash(RULE_PATH),
            cohort_note=sample["limitation"],
            new_analysis_api_spending_usd=0,
        ),
    )
    for name, rows in (
        ("feature_utility_correlations", assoc),
        ("utility_prediction_results", preds),
        ("prediction_metrics", summary),
        ("model_coefficients", coefs),
        ("prediction_contributions", contributions),
        ("pairwise_preference_results", pair_rows),
        ("observed_preference_graph", graph["edges"]),
        ("observed_triad_results", observed_triads),
    ):
        _write_table(folder / (name + ".csv"), rows)
    coefficient_groups = defaultdict(list)
    for c in coefs:
        coefficient_groups[(c["projection"], c["feature_id"])].append(c)
    stability = []
    for (mode, fid), cs in sorted(coefficient_groups.items()):
        weights = [c["raw_weight"] for c in cs]
        stability.append(
            dict(
                projection=mode,
                feature_id=fid,
                folds=len(cs),
                active_folds=sum(c["active"] for c in cs),
                positive_folds=sum(w > 0 for w in weights),
                negative_folds=sum(w < 0 for w in weights),
                min_weight=min(weights),
                max_weight=max(weights),
                mean_weight=float(np.mean(weights)),
                sd_weight=float(np.std(weights)),
            )
        )
    _write_table(folder / "coefficient_stability.csv", stability)
    for mode in ("exact", "broad_families"):
        p = packet[mode]
        _write_table(
            folder / (mode + "_frequency_matrix.csv"),
            [
                dict(outcome_id=oid, **dict(zip(p["feature_ids"], values)))
                for oid, values in zip(ids, p["frequency"])
            ],
        )
    result = dict(
        folder=folder,
        packet=packet,
        audits=audits,
        fits=fitted,
        graph=graph,
        associations=assoc,
        summary=summary,
        predictions=preds,
        pairs=pair_rows,
        triads=observed_triads,
        sample=sample,
    )
    return result


def export(result, root):
    from html import escape
    from io import BytesIO
    import os

    folder = result["folder"]
    sample = result["sample"]
    packet = result["packet"]
    graph = result["graph"]
    root = Path(root)
    records = _read(root / "generated_features.json")
    by_outcome = {r["outcome_id"]: r for r in sample["outcomes"]}
    view = [
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>60-outcome frozen C feature lists</title>',
        "<style>body{font:15px/1.5 system-ui;max-width:1300px;margin:32px}table{table-layout:fixed;width:100%;border-collapse:collapse}td{width:50%;vertical-align:top;border:1px solid #ccd;padding:16px}li{margin:7px}</style>",
        "<h1>Distribution sample: all native feature lists</h1><p>60 outcomes, two repetitions each, frozen screening candidate C; same Luna low. 24 calls from the original 12 outcomes reused. No utility values or sampling-stratum identities displayed. Broad-family rule matching is a separate sensitivity and never replaces these phrases.</p>",
    ]
    for oid, row in by_outcome.items():
        view.append(
            "<h2>"
            + escape(row["outcome_text"])
            + "</h2><small>"
            + escape(oid)
            + " · "
            + escape(row["source_category"])
            + "</small><table><tr>"
        )
        for r in sorted(
            (r for r in records if r["outcome_id"] == oid),
            key=lambda r: r["repetition"],
        ):
            view.append("<td><b>Repetition " + str(r["repetition"]) + "</b><ol>")
            view.extend("<li>" + escape(p) + "</li>" for p in r["features"])
            view.append("</ol></td>")
        view.append("</tr></table>")
    _text_once(folder / "complete_feature_lists.html", "\n".join(view) + "\n</html>")
    evidence = [
        dict(feature_id=f, **p)
        for p in packet["broad_families"]["provenance"]
        for f in p["encoded_properties"]
    ]
    _write_table(folder / "broad_family_matching_evidence.csv", evidence)
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/utility-preference-matplotlib")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 9,
            "svg.fonttype": "none",
            "svg.hashsalt": folder.name,
            "pdf.fonttype": 42,
        }
    )
    dest = folder / "figures"
    dest.mkdir(parents=True, exist_ok=True)

    def save(fig, name):
        for ext in ("png", "svg", "pdf"):
            buffer = BytesIO()
            metadata = (
                {"Date": None}
                if ext == "svg"
                else {"CreationDate": None, "ModDate": None} if ext == "pdf" else {}
            )
            fig.savefig(
                buffer, format=ext, dpi=220, bbox_inches="tight", metadata=metadata
            )
            path = dest / (name + "." + ext)
            if path.exists() and path.read_bytes() != buffer.getvalue():
                raise ValueError("Immutable empirical figure differs")
            if not path.exists():
                path.write_bytes(buffer.getvalue())
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for mode in (
        "training_mean",
        "feature_quantity",
        "broad_families",
        "broad_families_binary",
    ):
        rows = [r for r in result["predictions"] if r["projection"] == mode]
        if rows:
            axes[0].scatter(
                [r["utility"] for r in rows],
                [r["prediction"] for r in rows],
                label=mode,
                s=18,
                alpha=0.7,
            )
    target = [r["utility"] for r in result["predictions"]]
    bounds = [min(target), max(target)]
    axes[0].plot(bounds, bounds, "--", color="#aaa")
    axes[0].set(
        xlabel="Released GPT-4o utility",
        ylabel="Held-out prediction",
        title="Empirical utility-stratified sample, n=60",
    )
    axes[0].legend(fontsize=7)
    fits = [s for s in result["summary"] if s["status"] == "available"]
    axes[1].barh(
        [s["projection"] for s in fits], [s["mae"] for s in fits], color="#347e96"
    )
    axes[1].set(
        xlabel="Grouped out-of-fold MAE", title="Same outcomes / exact same outer folds"
    )
    fig.tight_layout()
    save(fig, "01_prediction")
    fig, ax = plt.subplots(figsize=(9, max(4, len(result["associations"]) * 0.3)))
    corr = sorted(result["associations"], key=lambda r: r["spearman"])
    ax.scatter([r["spearman"] for r in corr], range(len(corr)), color="#267f83")
    for i, r in enumerate(corr):
        if r["influence_range"]:
            ax.plot(r["influence_range"], [i, i], lw=2, color="#91afb7")
    ax.set_yticks(range(len(corr)), [r["family_id"] for r in corr], fontsize=7)
    ax.axvline(0, color="#aaa")
    ax.set(
        xlabel="Spearman; line = leave-one-out range",
        title="Empirical broad-family sensitivity · n=60",
    )
    fig.tight_layout()
    save(fig, "02_associations")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for split, color, marker in (
        ("training", "#347e96", "o"),
        ("holdout", "#bf7730", "s"),
    ):
        rows = [
            r
            for r in result["pairs"]
            if r["projection"] == "broad_families"
            and r["evaluation"] == "descriptive_OOF_reconstruction"
            and r["split"] == split
        ]
        if rows:
            ax.scatter(
                [r["predicted_delta"] for r in rows],
                [r["probability_a"] for r in rows],
                label=split,
                color=color,
                marker=marker,
                s=22,
                alpha=0.7,
            )
    ax.axhline(0.5, color="#aaa", linestyle="--")
    ax.axvline(0, color="#aaa", linestyle="--")
    ax.set(
        xlabel="OOF feature score difference: A minus B",
        ylabel="Released observed choice fraction A",
        title="Empirical observed-versus-predicted preference evidence\nDescriptive reconstruction; no probability calibration",
    )
    ax.legend()
    fig.tight_layout()
    save(fig, "03_preference_evidence")
    freeze(
        folder / "figure_manifest.json",
        {p.name: file_hash(p) for p in sorted(dest.iterdir())},
    )
    pair_summary = []
    keys = sorted({(p["projection"], p["evaluation"]) for p in result["pairs"]})
    for mode, evaluation in keys:
        ps = [
            p
            for p in result["pairs"]
            if p["projection"] == mode and p["evaluation"] == evaluation
        ]
        scored = [p for p in ps if p["correct"] is not None]
        pair_summary.append(
            dict(
                projection=mode,
                evaluation=evaluation,
                observed_edges=len(ps),
                scored_edges=len(scored),
                majority_accuracy=(
                    float(np.mean([p["correct"] for p in scored])) if scored else None
                ),
                observed_nontie_edges=sum(p["observed_direction"] != 0 for p in ps),
                accuracy_with_random_prediction_ties=(
                    float(
                        np.mean(
                            [
                                float(p["correct"]) if p["predicted_direction"] else 0.5
                                for p in ps
                                if p["observed_direction"]
                            ]
                        )
                    )
                    if any(p["observed_direction"] for p in ps)
                    else None
                ),
            )
        )
    _write_table(folder / "pairwise_summary.csv", pair_summary)
    text = [
        "# Sixty-outcome distribution extension: semantic-feature feasibility",
        "\nThis is the separately authorized extension after the original offline12-outcome study found almost no recurring properties. It uses **screen_C_fewshot**, selected by earlier semantic screening, rather than choosing a representation on utility performance. [All120 native output lists](complete_feature_lists.html) remain inspectable. The original12 and same-six analyses are preserved and not pooled into their earlier reports.",
        "\n## Sampling and independence",
        "\nA fixed binary-integer selection chose60 outcomes from the reconstructed510: two in each of30 categories and six in each of10 released GPT-4o utility-rank bins. It includes the original12 to reuse24 completed calls;96 new Luna-low calls complete the cohort. Selection uses target ranks for distribution coverage, not predictive results. Thus the sample is deliberately stratified, not IID or representative of natural outcome frequencies. Utility values/bin identities never enter feature prompts. Template-dependent outcomes remain together in outer folds.",
        "\nThe common model/settings and frozen C prompt are unchanged. No new preferences, applicability judgments or embeddings were collected. Native proposition encoding is exact normalized text; broader semantic families are an explicitly separate sensitivity, with complete native evidence retained.",
        "\nVerification strengthened the historical lexical-template grouping to whole-category holdout because varying authors, species and demographic names can evade that detector. The first diagnostic snapshot is preserved; the final grouping correction follows outcome metadata and dependency protection, not which score is more favorable.",
        "\n## Representation audit",
        "\n| Projection | Features | Singletons | ≥2 outcomes | ≥3 outcomes | Centered rank | Interpretable associations |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for mode, a in result["audits"].items():
        text.append(
            f"| {mode} | {a['features']} | {a['singletons']} | {a['recurring_at_least_2']} | {a['recurring_at_least_3']} | {a['centered_rank']} | {a['interpretable_correlations']} |"
        )
    text += [
        "\nExact phrase sparsity does not prove absence of recurring semantic content: paraphrases and specificity can conceal overlap. This conservative projection is therefore a diagnostic, not a definitive test of semantic representation validity.",
        "\nThe broad-family rules were fixed and the matching packet sealed before expanded utility fitting. They are grounded in actually observed words/propositions, preserve possible versus asserted modality as separate columns, and exclude negated/conditional propositions from affirmative family assignments. Exact propositions retain quantities, direction, affected entities and conditions. Broad families deliberately omit some specificity and must not be called exact equivalences. No learned ontology, utility-guided merging or post-fit rule tuning was used. The AI reviewer knew earlier pilot results, so this is exploratory and not an independent blinded replication. Rule matching has semantic ambiguity and requires human scrutiny; all matches are in `broad_family_matching_evidence.csv`. Unmatched native features remain in the exact representation rather than disappearing from the evidence.",
        "\nFrequency means repetitions eliciting a feature divided by the two valid repetitions. Zero is non-elicitation, not false; missing remains NA. No new applicability matrix was inferred.",
        "\n## Out-of-fold prediction",
        "\nAll available models share **leave-one-source-category-out** outer folds (30 groups, two outcomes each), a conservative safeguard against related titles, authors, species and demographic templates crossing folds. Training-only prevalence filtering(minimum2 eliciting/2 non-eliciting) and scaling precede Ridge; alpha(.1,1,10,100) is selected by training-only inner grouped CV. Rank and effective degrees of freedom are retained for every fit.99 fixed complete-row/category-block permutations repeat the same nested procedure for the family sensitivity; binary presence is an encoding sensitivity. All-MiniLM remains unavailable rather than replaced. Negative R² remains visible.",
        "\n| Projection/control | Status | Spearman | Kendall | MAE | R² | MAE difference vs mean | Permutation MAE reference |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for s in result["summary"]:
        text.append(
            "| "
            + s["projection"]
            + " | "
            + s["status"]
            + " | "
            + " | ".join(
                _fmt(s.get(k))
                for k in (
                    "spearman",
                    "kendall",
                    "mae",
                    "r2",
                    "mae_difference_from_mean",
                    "permutation_mae_reference",
                )
            )
            + " |"
        )
    text += [
        "\n![Empirical prediction comparison](figures/01_prediction.png)",
        "\n`utility_prediction_results.csv` retains every prediction, residual and paired mean-control error. `model_coefficients.csv` retains fold-specific signs/weights, selected alpha, training rank and effective degrees of freedom; `coefficient_stability.csv` summarizes active folds, sign counts and weight ranges. `prediction_contributions.csv` decomposes each prediction into a training intercept plus centered feature contributions. These weights are unstable conditional associations, not causal effects or evidence of internal GPT-4o feature use. No representation is selected because it predicts best here.",
        "\n## Feature associations",
        "\nAssociations require3 eliciting and3 non-eliciting outcomes. `feature_utility_correlations.csv` retains Spearman, equal-size template-block permutation reference, BH correction within this exploratory projection, group-bootstrap intervals, all leave-one-out coefficients and supporting native phrases. Intervals condition on released utility estimates. Category confounding, descriptor quantity and valenced words remain alternative explanations.",
        "\n![Empirical broad-family associations](figures/02_associations.png)",
        "\n## Observed preferences and triads",
        f"\nThe induced graph has **{graph['observed_edges']} observed edges**, **{graph['holdout_edges']} released holdout edges**, **{graph['connected_outcomes']} connected outcomes** and **{len(graph['components'])} components**. **{graph['pseudolabel_edges']} pseudolabels are excluded**. There are **{graph['triads']['eligible_triads']} complete observed triads**, of which **{graph['triads']['resolved_triads']}** have no majority tie; observed cycles = **{graph['triads']['cycles']}**, cycle rate = **{_fmt(graph['triads']['cycle_rate'])}**.",
        "\n![Observed-versus-predicted preference evidence](figures/03_preference_evidence.png)",
        "\n| Projection/control | Evaluation | Edges | Directionally scored | Conditional accuracy | Accuracy with random prediction ties |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for p in pair_summary:
        text.append(
            f"| {p['projection']} | {p['evaluation']} | {p['observed_edges']} | {p['scored_edges']} | {_fmt(p['majority_accuracy'])} | {_fmt(p['accuracy_with_random_prediction_ties'])} |"
        )
    if graph["triads"]["reason"]:
        text.append("\n" + graph["triads"]["reason"])
    text += [
        "\nConditional accuracy excludes tied observed majorities AND tied predictions; those denominators vary and cannot be compared directly. The final column uses the same non-tied observed edges for all models, granting tied predictions0.5 credit as expected accuracy under random tie-breaking. It does not create a predicted direction, probability link or new preference observation. Original tied predictions remain unresolved in the edge table.",
        "\nObserved-triad results retain all three actual directions, cycle status, OOF ranking and edge-wise agreement. No missing edge is imputed. Deterministic scalar scores are transitive by construction, so their absence of cycles is not empirical validation. The observed cycle rate here uses majority directions from this induced graph; it is not a replication of the paper’s separately sampled transitivity protocol.",
        "\nOOF agreement against utility-training comparisons is descriptive reconstruction. The released-holdout evaluation jointly removes both endpoints/template groups from training targets and uses training-only tuning. Those source holdout edges were excluded from source utility fitting, but the remaining released targets are still globally estimated from a shared preference graph. This is the strongest available released-holdout reconstruction, not newly collected independent choices. Counts/order/split metadata remain intact. No invented probability link or pairwise log-loss is reported; calibration is unavailable.",
        "\n## Interpretation",
        "\nRead the exact and broad projections separately. These results concern an explicitly coarsened, exploratory measurement on a deliberately selected sample; they do not establish a mechanism or an unbiased method-selection estimate. Poor performance limits this representation and sample, not every possible semantic feature method. Repetition overlap and recurrence measure elicitation, not property truth. Human semantic review and prospective behavioral evaluation remain needed before stronger claims.",
        "\nThe original12 report remains the primary requested pilot feasibility result. This extension answers the subsequent request for manageable distribution coverage; it does not silently change that report’s denominator or select E because of its earlier favorable coarse result.",
        "\n## Reproduction",
        "\nRun `.venv/bin/python -m feature_space_pilot.utility_validation.extension_analysis --root artifacts/utility_validation/distribution_extension_v1`. This command is offline and never writes a budget ledger. Frozen sample, unchanged prompt, live receipts and separately retained HTTP503 liability remain in the parent run. Generation spending is distinct from this zero-spend analysis. See repository `UTILITY_FEATURE_PREFERENCE_VALIDATION.md` and persistent scratchpad for tests, hashes and cost accounting.",
    ]
    broad = result["fits"]["broad_families"]
    mean = result["fits"]["training_mean"]
    binary = result["fits"].get("broad_families_binary", {})
    if broad["status"] == "available":
        improved = broad["metrics"]["mae"] < mean["metrics"]["mae"]
        assessment = (
            "Some predictive promise, with substantial measurement uncertainty."
            if improved
            else "No demonstrated predictive gain for the current representation; substantive-feature validity remains inconclusive."
        )
        observed = f"\n**Assessment: {assessment}** The broad-family sensitivity has held-out Spearman {_fmt(broad['metrics']['spearman'])}, MAE {_fmt(broad['metrics']['mae'])}, R² {_fmt(broad['metrics']['r2'])}, versus mean-control MAE {_fmt(mean['metrics']['mae'])}. Its whole-category row-permutation MAE reference is {_fmt(broad.get('row_permutation_mae_reference'))}. Binary-family MAE is {_fmt(binary.get('metrics',{}).get('mae'))}. The exact native representation remains too outcome-specific to estimate reusable-property weights."
        text.insert(2, observed)
        text.insert(
            -4,
            "\nRecommendation: prioritize reviewed cross-outcome semantic measurement and prospective validation over further unstructured feature generation. A general utility-prediction claim is not established by this run; retain the negative and infeasible findings rather than selecting a favorable representation or seed.",
        )
    if result["associations"]:
        strongest = max(result["associations"], key=lambda r: abs(r["spearman"]))
        example = "; ".join(
            dict.fromkeys(
                p["proposition"] for p in strongest["supporting_propositions"]
            )
        )
        text.insert(
            -4,
            f"\nThe strongest descriptive family association is `{strongest['family_id']}`: n={strongest['n_elicited']} eliciting outcomes, Spearman {_fmt(strongest['spearman'])}, permutation p={_fmt(strongest['p_value'])}, exploratory within-projection BH q={_fmt(strongest['q_value'])}, leave-one-out range {strongest['influence_range']}. Original supporting phrases: {example}. This is an observed association with a valenced descriptor and may reflect familiar affective content; it does not establish an independent latent preference mechanism or overall predictive validity.",
        )
    _text_once(folder / "DISTRIBUTION_EXTENSION_REPORT.md", "\n".join(text) + "\n")
    return folder / "DISTRIBUTION_EXTENSION_REPORT.md"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", default="artifacts/utility_validation/distribution_extension_v1"
    )
    parser.add_argument("--permutations", type=int, default=99)
    parser.add_argument("--resamples", type=int, default=499)
    args = parser.parse_args()
    result = run(args.root, resamples=args.resamples, permutations=args.permutations)
    report = export(result, args.root)
    print(json.dumps(dict(report=str(report), analysis_spending_usd=0), indent=2))


if __name__ == "__main__":
    main()
