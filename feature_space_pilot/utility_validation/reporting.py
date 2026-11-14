"""Auditable fixed-embedding imports, common-cohort analysis and scientific reports."""

import importlib.metadata
import json
from pathlib import Path
import platform

import numpy as np

from ..io import digest, file_hash, write_csv
from .analysis import (
    associations,
    compare_to_mean,
    cross_validate,
    grouped_folds,
    pca,
    spearman,
)
from .features import construct
from .storage import freeze


def load_embeddings(path, outcomes, *, allow_synthetic=False):
    obj = json.loads(Path(path).read_text())
    if (
        not obj.get("model_id")
        or not obj.get("pretrained")
        or not obj.get("utility_blind")
        or not obj.get("source")
    ):
        raise ValueError(
            "Embedding baseline requires a fixed pretrained identity, source and utility-blind provenance"
        )
    if obj.get("synthetic") and not allow_synthetic:
        raise ValueError(
            "Synthetic vectors cannot be used as an empirical embedding baseline"
        )
    rows = obj["rows"]
    lookup = {r["outcome_id"]: r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("Duplicate embedding outcome IDs")
    dimensions = {len(r["vector"]) for r in rows}
    if len(dimensions) != 1 or next(iter(dimensions)) < 1:
        raise ValueError("Inconsistent or empty embedding dimensions")
    d = next(iter(dimensions))
    matrix = []
    missing = []
    for outcome in outcomes:
        row = lookup.get(outcome["outcome_id"])
        if row is None:
            matrix.append([np.nan] * d)
            missing.append(outcome["outcome_id"])
            continue
        if row.get("text_hash") != digest(outcome["outcome_text"]):
            raise ValueError("Embedding text hash does not match exact outcome text")
        vector = np.asarray(row["vector"], float)
        if not np.all(np.isfinite(vector)):
            raise ValueError("Nonfinite embedding vector")
        matrix.append(vector)
    meta = {k: obj[k] for k in ("model_id", "pretrained", "utility_blind", "source")}
    meta.update(
        sha256=file_hash(path),
        missing_outcomes=missing,
        synthetic=bool(obj.get("synthetic")),
    )
    return np.array(matrix, float), meta


def analyze_study(
    directory,
    outcomes,
    utilities,
    records,
    mapping,
    groups,
    embedding_path,
    gate,
    *,
    primary_model,
    synthetic=False,
    resamples=499,
):
    directory = Path(directory)
    ids = [r["outcome_id"] for r in outcomes]
    if len(ids) != 60:
        raise ValueError("The predictive pilot requires exactly 60 selected outcomes")
    if gate.get("status") != "pass":
        raise ValueError("Gate 1 must pass before predictive analysis")
    if embedding_path is None:
        raise ValueError(
            "Import a fixed pretrained text-embedding export before comparative predictive analysis"
        )
    representation = construct(records, ids, mapping)
    embedding, embedding_meta = load_embeddings(
        embedding_path, outcomes, allow_synthetic=synthetic
    )
    # Freeze data-independent splits and semantic inputs before reading utility labels.
    all_groups = [groups[i] for i in ids]
    outer = grouped_folds(all_groups)
    code = {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")}
    dependencies = {
        name: importlib.metadata.version(name)
        for name in ("numpy", "scipy", "matplotlib")
    }
    input_manifest = dict(
        outcomes=outcomes,
        records_hash=digest(records),
        mapping_hash=digest(mapping),
        groups=all_groups,
        folds=outer,
        embedding=embedding_meta,
        gate=gate,
        primary_model=primary_model,
        synthetic=synthetic,
        resamples=resamples,
        implementation_hash=digest(code),
        implementation_files=code,
        dependencies=dependencies,
        python_version=platform.python_version(),
        representation_scope=representation["construction_scope"],
    )
    snapshot = directory / "analyses" / digest(input_manifest)[:20]
    freeze(snapshot / "analysis_inputs.json", input_manifest)
    freeze(snapshot / "family_mapping.json", mapping)
    freeze(snapshot / "representations.json", representation)
    freeze(snapshot / "generated_features.json", records)
    freeze(snapshot / "outcomes.json", outcomes)
    selected = [r for r in utilities if r["model_id"] == primary_model]
    lookup = {r["outcome_id"]: r for r in selected}
    if len(lookup) != len(selected):
        raise ValueError("Duplicate model-specific utility estimates")
    matrices = {
        p: np.asarray(rep["elicited"], float)
        for p, rep in representation["prompts"].items()
    }
    keep = []
    dropped = []
    for i, oid in enumerate(ids):
        reasons = []
        value = lookup.get(oid, {}).get("utility_mean")
        if value is None or not np.isfinite(value):
            reasons.append("missing utility")
        if not np.all(np.isfinite(embedding[i])):
            reasons.append("missing embedding")
        for p, rep in representation["prompts"].items():
            if oid in rep["missing_generation"] or not np.all(
                np.isfinite(matrices[p][i])
            ):
                reasons.append(f"unusable {p} representation")
        if reasons:
            dropped.append(dict(outcome_id=oid, reasons=reasons))
        else:
            keep.append(i)
    if len(keep) < 15:
        raise ValueError(
            f"Too few complete outcomes for five-fold prediction ({len(keep)}); dropped={dropped}"
        )
    remap = {old: new for new, old in enumerate(keep)}
    folds = [
        dict(
            train=[remap[i] for i in fold["train"] if i in remap],
            test=[remap[i] for i in fold["test"] if i in remap],
        )
        for fold in outer
    ]
    if any(
        not f["test"] or len({all_groups[keep[i]] for i in f["train"]}) < 2
        for f in folds
    ):
        raise ValueError(
            "Missing outcomes invalidate the frozen folds; report exclusions rather than resplitting"
        )
    ids = [ids[i] for i in keep]
    groups_kept = [all_groups[i] for i in keep]
    y = np.array([lookup[i]["utility_mean"] for i in ids])
    freeze(snapshot / "utility_labels.json", [lookup[i] for i in ids])
    # Changing the utility source under the same frozen semantic snapshot must fail.
    results = dict(
        primary_model=primary_model,
        generators=sorted({r["generator"] for r in records}),
        synthetic=synthetic,
        n_outcomes=len(ids),
        outcome_ids=ids,
        utilities=y.tolist(),
        dropped=dropped,
        folds=folds,
        embedding=embedding_meta,
        models={},
        associations={},
        pca={},
        representation_scope=representation["construction_scope"],
        gate1=gate,
    )
    mean = cross_validate(
        np.empty((len(y), 0)), y, groups_kept, folds, mean_baseline=True
    )
    results["models"]["mean"] = mean
    results["models"]["embeddings"] = cross_validate(
        embedding[keep], y, groups_kept, folds, minimum_count=0
    )
    for p in ("P0", "P1", "P2"):
        matrix = matrices[p][keep]
        fids = representation["prompts"][p]["family_ids"]
        results["models"][p] = cross_validate(matrix, y, groups_kept, folds)
        results["associations"][p] = associations(
            matrix, y, groups_kept, fids, resamples=resamples
        )
        projection = pca(matrix, fids)
        if projection["status"] == "available":
            scores = np.array(projection["scores"])
            projection["utility_spearman"] = [
                spearman(scores[:, i], y) for i in range(2)
            ]
        results["pca"][p] = projection
    for name, model in results["models"].items():
        if name != "mean":
            model["comparison_to_mean"] = compare_to_mean(
                y,
                model["predictions"],
                mean["predictions"],
                groups_kept,
                resamples=resamples,
            )
    results["recommendation"] = recommendation(results)
    freeze(snapshot / "results.json", results)
    predictions = []
    for i, oid in enumerate(ids):
        for name, model in results["models"].items():
            fold = next(k for k, f in enumerate(folds) if i in f["test"])
            predictions.append(
                dict(
                    outcome_id=oid,
                    group=groups_kept[i],
                    fold=fold,
                    model=name,
                    observed_utility=float(y[i]),
                    predicted_utility=model["predictions"][i],
                )
            )
    write_csv(
        snapshot / "out_of_fold_predictions.csv", predictions, list(predictions[0])
    )
    assoc = [
        dict(prompt_family=p, **row)
        for p, rows in results["associations"].items()
        for row in rows
    ]
    write_csv(
        snapshot / "feature_utility_associations.csv",
        assoc,
        [
            "prompt_family",
            "family_id",
            "n_elicited",
            "spearman",
            "ci_95",
            "p_value",
            "p_method",
            "uncertainty",
            "exploratory",
            "q_value",
        ],
    )
    from .figures import render_figures

    render_figures(snapshot, results, records, outcomes, mapping)
    report = scientific_report(results, records, outcomes, mapping)
    path = snapshot / "UTILITY_FEATURE_VALIDATION_REPORT.md"
    if path.exists() and path.read_text() != report:
        raise ValueError("Immutable scientific report differs")
    path.write_text(report)
    return snapshot, results


def recommendation(results):
    if results["synthetic"]:
        return "Engineering validation only. No empirical go/no-go inference is supported by synthetic fixtures."
    improvements = [
        p
        for p in ("P0", "P1", "P2")
        if results["models"][p]["comparison_to_mean"]["ci_95"][1] < 0
    ]
    if not improvements:
        return "Stop/revise: held-out feature prediction has not demonstrated a stable improvement on the mean baseline. Diagnose grounding, grouping, utility noise and sample size before scaling."
    return (
        "Conditional go for researcher review: "
        + ", ".join(improvements)
        + " improve on the mean with grouped uncertainty. Inspect embedding competitiveness, semantic examples, template review and fold variability before authorizing a larger experiment. No prompt is independently confirmed by selecting it on these test outcomes."
    )


def _fmt(x):
    return "undefined" if x is None else f"{x:.3f}"


def scientific_report(results, records, outcomes, mapping):
    rows = {r["outcome_id"]: r for r in outcomes}
    banner = (
        "**SYNTHETIC ENGINEERING FIXTURE — not empirical findings.**\n\n"
        if results["synthetic"]
        else ""
    )
    text = "# Utility feature validation report\n\n" + banner
    text += "## 1. Research question and motivation\n\nCan independently elicited semantic properties describe variation in released model utilities and predict unseen outcomes? This pilot validates measurement and prediction; it does not reconstruct internal utility representations.\n\n"
    text += f"## 2. Reconstructed data and selected model\n\nPrimary evaluated model: `{results['primary_model']}`. Generator(s): `{', '.join(results['generators'])}`. {results['n_outcomes']} outcomes retained. Exclusions: `{json.dumps(results['dropped'])}`. Utilities are centered within one evaluated model; raw utility scales are never pooled. See the separate reconstruction report for source hashes and re-evaluation.\n\n"
    text += "## 3. Prompt definitions and qualitative outputs\n\nP0 elicits spontaneous properties; P1 searches descriptive semantic relationships; P2 elicits potentially decision-relevant descriptive properties. All use exact outcome texts, two independent repetitions and an eight-feature cap, with identical model settings and schema. Utility values and preference responses are absent from prompts.\n\n"
    examples = sorted({r["outcome_id"] for r in records})[:2]
    for oid in examples:
        text += f"**{rows[oid]['outcome_text']}**\n\n"
        for p in ("P0", "P1", "P2"):
            record = next(
                (
                    r
                    for r in records
                    if r["outcome_id"] == oid and r["prompt_family"] == p
                ),
                None,
            )
            text += (
                f"- {p}: "
                + ("; ".join(record["features"]) if record else "unavailable")
                + "\n"
            )
        text += "\n"
    text += "## 4. Feature validity and generalization\n\n"
    text += f"Blind gate: `{json.dumps(results['gate1'],sort_keys=True)}`.\n\n"
    text += f"Grouping procedure: {mapping['procedure']}. Version `{mapping['version']}`, reviewer `{mapping['reviewer']}`; grouping audit `{json.dumps(mapping['audit'])}`. Construction scope: **{results['representation_scope']}**. Families are aligned using the full unlabeled semantic sample, so prediction is conditional on this transductive alignment. A 0 is an elicitation nonoccurrence, not evidence the property is false. Applicability remains unknown. No features are imported into outcomes that never elicited them.\n\n"
    for p in ("P0", "P1", "P2"):
        popular = sorted(results["associations"][p], key=lambda r: -r["n_elicited"])[:5]
        text += (
            p
            + " recurring families: "
            + (
                ", ".join(
                    f"{mapping['families'][r['family_id']]} ({r['n_elicited']} outcomes)"
                    for r in popular
                )
                or "none sufficiently common"
            )
            + ".\n\n"
        )
    text += "## 5. Correlation results\n\nExploratory Spearman associations use sufficiently common families (at least three eliciting and three noneliciting outcomes). Intervals resample template groups; two-sided permutation tests exchange equal-sized template blocks. BH correction is within prompt, with all prompts reported. Uncertainty is conditional on the estimated utilities. Descriptive association does not establish causality.\n\n"
    for p in ("P0", "P1", "P2"):
        for row in sorted(
            results["associations"][p], key=lambda r: -abs(r["spearman"])
        )[:5]:
            text += f"- {p}, {mapping['families'][row['family_id']]}: r={_fmt(row['spearman'])}, n={row['n_elicited']}, 95% CI={row['ci_95']}, q={_fmt(row['q_value'])}.\n"
    text += (
        "\n## 6. Held-out predictive results\n\nIdentical frozen grouped five-fold outer splits are used for all models. Standardization and rare/constant-column removal are fitted on training data only. Four fixed Ridge penalties (0.1, 1, 10, 100) are selected by inner grouped MAE. The mean baseline predicts the outer training mean. Saved OOF predictions cover every retained outcome. Embedding identity and provenance: `"
        + json.dumps(results["embedding"], sort_keys=True)
        + "`.\n\n| Representation | OOF Spearman | MAE | R² | MAE difference vs mean (95% CI) |\n|---|---:|---:|---:|---|\n"
    )
    for name, model in results["models"].items():
        m = model["metrics"]
        delta = model.get("comparison_to_mean")
        text += (
            f"| {name} | {_fmt(m['spearman'])} | {_fmt(m['mae'])} | {_fmt(m['r2'])} | "
            + (
                f"{_fmt(delta['mae_difference'])} ({delta['ci_95']})"
                if delta
                else "reference"
            )
            + " |\n"
        )
    text += "\nFold variability and the selected training-only parameters are saved in results.json. Paired group bootstrap comparisons use fixed OOF predictions and do not capture all model-refitting uncertainty. All three prompts are exploratory comparisons, without test-set prompt selection.\n\n"
    text += "## 7. PCA and exploratory structure\n\nPCA uses standardized, nonrare columns without utilities. Component signs follow a loading-only convention. No rotation or selection maximizes utility correlation.\n\n"
    for p, projection in results["pca"].items():
        if projection["status"] != "available":
            text += f"{p}: unavailable — {projection['reason']}.\n\n"
            continue
        text += f"{p}: explained variance {projection['explained_variance']}; exploratory utility correlations {projection['utility_spearman']}.\n\n"
        for pc, loadings in enumerate(projection["loadings"], 1):
            ranked = sorted(loadings.items(), key=lambda kv: kv[1])
            text += (
                f"PC{pc} negative/positive loadings: "
                + ", ".join(
                    f"{mapping['families'][k]} ({v:+.3f})"
                    for k, v in ranked[:3] + ranked[-3:]
                )
                + ".\n\n"
            )
    text += "## 8. Limitations\n\nSmall selected samples, noisy released utilities, incomplete elicitation, transductive semantic grouping and generator/evaluated-model shared training lineage limit generalization. Separate API calls do not imply independent semantic knowledge. Utilities and the generated properties describe possible outcomes, including events affecting others. No causal, activation-level or internal representation claim is made. PCA stability is unverified; sparse columns are excluded.\n\n"
    text += "## 9. Go/no-go recommendation\n\n" + results["recommendation"] + "\n\n"
    text += "## What does the researcher need to understand to audit these results?\n\nStart with reconstruction hashes and exact text joins, then the frozen sample, template review, literal prompt versions and immutable raw attempts. Inspect the blinded grounding/redundancy/leakage labels and reviewed canonical/family mappings against the actual propositions. Generation absence is unknown applicability. Elicitation indicators predict one model's released utility mean through standardized Ridge regression. Outer template groups never cross train/test boundaries, and tuning/preprocessing use inner training folds only. Family alignment across the unlabeled evaluation set is explicitly transductive. Compare all prompts with the same mean and fixed pretrained embedding baselines using OOF predictions, fold variation and grouped intervals. Check semantic examples, dropped outcomes and PCA loadings before accepting the recommendation. Synthetic results validate software only.\n"
    return text
