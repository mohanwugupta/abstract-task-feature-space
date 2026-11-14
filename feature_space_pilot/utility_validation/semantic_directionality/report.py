"""Evidence-based research synthesis; no fitting or utility-guided adjustments."""

from collections import Counter, defaultdict
import csv
import importlib.metadata
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from ...io import file_hash
from ..storage import freeze
from ..comparison import _text_once
from ..feature_preference_validation import _write_table
from ..embedding_pca.inputs import read
from .inputs import root, verify
from .analysis import verify_analysis


def fmt(x):
    return "unavailable" if x is None else f"{float(x):.3f}"


def evidence_state(full, selected, change):
    if full and full[1] < 0.5:
        return (
            "Full-space accessibility diagnostic fails; absence of information unproven"
        )
    if (
        full
        and selected
        and change
        and full[0] > 0.5
        and change[1] < 0
        and selected[1] <= 0.5
    ):
        return "PCA accessibility loss"
    if full and selected and full[0] > 0.5 and selected[0] > 0.5:
        return "Accessible before and after selected PCA"
    return "Ambiguous or underpowered"


def interval(x):
    return "unavailable" if x is None else "[" + fmt(x[0]) + ", " + fmt(x[1]) + "]"


def csv_rows(path):
    with Path(path).open(newline="") as h:
        return list(csv.DictReader(h))


def number(value):
    return float(value) if value not in ["", None] else None


def plots(folder, summary, similarity, retention, sensitivity):
    os.environ.setdefault(
        "MPLCONFIGDIR",
        str(Path(tempfile.gettempdir()) / "semantic_directionality_matplotlib"),
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME",
        str(Path(tempfile.gettempdir()) / "semantic_directionality_cache"),
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "figure.dpi": 120,
            "svg.hashsalt": "semantic_directionality_v1",
        }
    )
    folder.mkdir(exist_ok=True)
    files = []

    def save(fig, name):
        fig.tight_layout()
        for ext in ["png", "svg", "pdf"]:
            p = folder / (name + "." + ext)
            metadata = (
                {"CreationDate": None, "ModDate": None}
                if ext == "pdf"
                else {"Date": None} if ext == "svg" else None
            )
            fig.savefig(p, bbox_inches="tight", metadata=metadata)
            files.append(p.name)
        plt.close(fig)

    strata = ["consequence", "enablement", "actor", "beneficiary", "success"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, name in zip(axes, ["mpnet", "minilm"]):
        for offset, key, color, label in [
            (-0.18, "full", "#277e91", "Full embedding"),
            (0.18, "selected", "#ad6b40", "Frozen selected PCA"),
        ]:
            rs = (
                summary[name]["full"]
                if key == "full"
                else summary[name]["projected"]["selected"]
            )
            lookup = {r["stratum"]: r for r in rs}
            means = np.array([lookup[s]["balanced_accuracy"] for s in strata])
            ci = np.array([lookup[s]["interval"] for s in strata])
            x = np.arange(5) + offset
            ax.bar(x, means, width=0.36, color=color, label=label)
            ax.errorbar(
                x,
                means,
                yerr=np.maximum(0, np.vstack([means - ci[:, 0], ci[:, 1] - means])),
                fmt="none",
                capsize=3,
                color="#203340",
            )
        ax.axhline(0.5, color="#657682", ls="--")
        ax.set_xticks(np.arange(5), labels=strata, rotation=35, ha="right")
        ax.set_ylim(0, 1.08)
        ax.set_title(name)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.25), fontsize=9)
    axes[0].set_ylabel("Cross-topic AND cross-template balanced accuracy")
    fig.suptitle("Five-topic bootstrap intervals; PCA folds averaged within pair")
    save(fig, "cross_topic_recoverability")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    colors = ["#277e91", "#ad6b40", "#7b66a7", "#54864d", "#bd5666"]
    for ax, name in zip(axes, ["mpnet", "minilm"]):
        for s, color in zip(strata, colors):
            vals = []
            lo = []
            hi = []
            for k in [2, 5, 10, 20]:
                rows = [
                    r
                    for r in retention
                    if r["model"] == name
                    and r["stratum"] == s
                    and r["representation"] == str(k)
                ]
                folds = defaultdict(list)
                for r in rows:
                    folds[r["fold"]].append(float(r["retained_squared_fraction"]))
                means = [np.mean(v) for v in folds.values()]
                vals.append(np.mean(means))
                lo.append(min(means))
                hi.append(max(means))
            ax.plot(range(4), vals, "o-", label=s, color=color)
            ax.fill_between(range(4), lo, hi, alpha=0.08, color=color)
        ax.set_xticks(range(4), labels=[2, 5, 10, 20])
        ax.set_xlabel("Retained components")
        ax.set_title(name)
        ax.set_ylim(0, 1)
    axes[0].set_ylabel("Squared contrast energy retained")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=8)
    fig.suptitle("Shading = range of 30 correlated predictive PCA fold means")
    save(fig, "pca_retention")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax, name in zip(axes, ["mpnet", "minilm"]):
        ids = sorted({r["substitution_id"] for r in sensitivity})
        expected = {
            r["substitution_id"]: number(r["expected_modified_minus_original"])
            for r in sensitivity
            if r["model"] == name
        }
        for j, ident in enumerate(ids):
            rows = [
                r
                for r in sensitivity
                if r["model"] == name and r["substitution_id"] == ident
            ]
            primary = next(r for r in rows if r["own_category_held_out"] == "True")
            ys = [float(r["prediction_change"]) for r in rows]
            ax.scatter([j] * len(ys), ys, s=10, color="#9ba9b1", alpha=0.4)
            good = number(primary["directional_agreement"])
            color = "#277e91" if good == 1 else "#ad6b40" if good == 0 else "#657682"
            ax.scatter(
                j,
                float(primary["prediction_change"]),
                s=60,
                color=color,
                edgecolor="white",
                zorder=3,
            )
        ax.axhline(0, color="#657682", ls="--")
        ax.set_xticks(
            range(len(ids)),
            labels=[
                i + (" ↑" if expected[i] == 1 else " ↓" if expected[i] == -1 else " ?")
                for i in ids
            ],
            rotation=45,
            ha="right",
        )
        ax.set_title(name)
    axes[0].set_ylabel("Frozen utility score change (modified minus original)")
    fig.suptitle(
        "Large point: original held-out fold; grey: all frozen contexts\nArrows: warranted direction; ?: no ordering. Teal agrees, orange reverses."
    )
    save(fig, "frozen_model_sensitivity")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, name in zip(axes, ["mpnet", "minilm"]):
        for j, s in enumerate(strata):
            rows = [r for r in similarity if r["model"] == name and r["stratum"] == s]
            values = [float(r["similarity_margin"]) for r in rows]
            ax.scatter(
                np.linspace(j - 0.12, j + 0.12, len(values)),
                values,
                s=28,
                color=colors[j],
            )
            ax.plot([j - 0.2, j + 0.2], [np.mean(values)] * 2, color="#203340")
        ax.axhline(0, color="#657682", ls="--")
        ax.set_xticks(range(5), labels=strata, rotation=35, ha="right")
        ax.set_title(name)
    axes[0].set_ylabel("Cosine(A, paraphrase) − cosine(A, reversal)")
    fig.suptitle(
        "Positive margin favors the paraphrase; proximity alone is not recoverability"
    )
    save(fig, "similarity_margins")
    return files


def report(config, *, recompute=False):
    verify_analysis(config)
    folder = root(config) / "reports"
    manifest = folder / "manifest.json"
    if manifest.exists() and not recompute:
        verify_report(config)
        return dict(report=str(folder / "SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md"))
    folder.mkdir(exist_ok=True)
    analysis = root(config) / "analysis"
    summary = read(analysis / "summary.json")
    data = read(root(config) / "dataset.json")
    similarity = csv_rows(analysis / "triplet_similarity.csv")
    retentions = csv_rows(analysis / "pca_difference_retention.csv")
    sensitivity = csv_rows(analysis / "frozen_utility_sensitivity.csv")
    probes = csv_rows(analysis / "cross_topic_predictions.csv")
    decision = summary["decision"]
    source = read(config["source_config"])
    figures = plots(folder / "figures", summary, similarity, retentions, sensitivity)
    topic_rows = []
    for name in source["models"]:
        for s in sorted({r["stratum"] for r in data["pairs"]}):
            for topic in sorted({r["topic"] for r in data["pairs"]}):
                full = [
                    number(r["balanced_correct"])
                    for r in probes
                    if r["model"] == name
                    and r["representation"] == "full"
                    and r["stratum"] == s
                    and r["topic"] == topic
                ]
                selected = [
                    r
                    for r in probes
                    if r["model"] == name
                    and r["representation"] == "selected"
                    and r["stratum"] == s
                    and r["topic"] == topic
                ]
                folds = defaultdict(list)
                for r in selected:
                    if number(r["balanced_correct"]) is not None:
                        folds[r["fold"]].append(float(r["balanced_correct"]))
                rates = [np.mean(v) for v in folds.values()]
                topic_rows.append(
                    dict(
                        model=name,
                        stratum=s,
                        topic=topic,
                        n_pairs=len(full),
                        full_balanced_accuracy=(
                            float(np.mean([v for v in full if v is not None]))
                            if any(v is not None for v in full)
                            else None
                        ),
                        selected_pca_accuracy=float(np.mean(rates)) if rates else None,
                        selected_fold_min=float(min(rates)) if rates else None,
                        selected_fold_max=float(max(rates)) if rates else None,
                    )
                )
    _write_table(folder / "topic_diagnostics.csv", topic_rows)
    embedding = [
        "# Original embedding validity",
        "\nThese synthetic fixtures test semantic accessibility, not GPT-4o preferences or universal evaluative meaning. Similarity and recoverability are distinct. A near-identical reversal can differ in a small but consistently recoverable direction. No raw utility labels enter these diagnostics.",
        "\n## Similarity by model, relation and topic",
        "\n| Model | Class | Topic | N | Mean cosine margin | Paraphrase closer |",
        "|---|---|---|---:|---:|---:|",
    ]
    for name in source["models"]:
        for condition in "ABCD":
            for topic in sorted({r["topic"] for r in data["pairs"]}):
                rows = [
                    r
                    for r in similarity
                    if r["model"] == name
                    and r["relation_class"] == condition
                    and r["topic"] == topic
                ]
                embedding.append(
                    f"| {name} | {condition} | {topic} | {len(rows)} | {np.mean([float(r['similarity_margin']) for r in rows]):.4f} | {np.mean([float(r['paraphrase_closer']) for r in rows]):.2f} |"
                )
    embedding += [
        "\n## Directional recoverability",
        "\nEach test contrast is oriented toward the predeclared semantic relation, not utility. Its prototype averages unit contrasts from other topics AND another template family. All related templates and the entire held-out topic are excluded. Actor and beneficiary labels specify identity, never good/bad. Both contrast orders produce balanced classes; ties get0.5 credit. No high-dimensional fitted probe or tuning is used.",
        "\n| Model | Stratum | Balanced accuracy |95% topic resampling interval | Exact block-sign tail p | Null mean | Available pairs |",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for name in source["models"]:
        for r in summary[name]["full"]:
            embedding.append(
                f"| {name} | {r['stratum']} | {fmt(r['balanced_accuracy'])} | {interval(r['interval'])} | {fmt(r['exact_topic_sign_p'])} | {fmt(r['null_mean_accuracy'])} | {r['n_available']}/{r['n_pairs']} |"
            )
    embedding += [
        "\nOnly five topics are available. Intervals resample fixed per-topic errors and are conditional, approximate ranges, not a validated population confidence guarantee. The32 exhaustive topic-block sign flips rebuild prototypes; identity is included and global sign symmetry limits the p-value resolution to at least2/32. These controls must not be described as strong significance evidence at0.05. Probes are a stringent cross-topic/cross-template accessibility test; their failure does not establish that no alternative representation reader could recover the relation.",
        "\n![Paraphrase versus reversal](figures/similarity_margins.png)",
        "\n![Cross-topic accessibility](figures/cross_topic_recoverability.png)",
        "\n## Counterexamples and successful similarity cases",
    ]
    for name in source["models"]:
        rows = sorted(
            [r for r in similarity if r["model"] == name],
            key=lambda r: float(r["similarity_margin"]),
        )
        for r in rows[:3] + rows[-3:]:
            embedding += [
                f"\n- {name} {r['pair_id']}, margin{float(r['similarity_margin']):+.4f}: **{r['original']}** / reversal: {r['reversal']} / paraphrase: {r['paraphrase']}"
            ]
    embedding += [
        "\nAll raw cosines, margins, exact sentences, canonical labels and confounds are in [triplet_similarity.csv](../analysis/triplet_similarity.csv). Every prototype training pair is in [cross_topic_predictions.csv](../analysis/cross_topic_predictions.csv); negative controls are in [topic_block_nulls.csv](../analysis/topic_block_nulls.csv). Full/PCA results by held-out topic are in [topic_diagnostics.csv](topic_diagnostics.csv)."
    ]
    _text_once(folder / "embedding_validity_report.md", "\n".join(embedding) + "\n")
    pca = [
        "# PCA information retention and accessibility",
        "\nEvery basis is an actual original category-held-out predictive PCA fit. Each has validated training outcome/sentence indices, category separation and orthonormal axes. No global descriptive PCA is loaded. No new PCA or regression is fitted to the diagnostic sentences. K2/5/10/20 are fixed; selected K was selected in the earlier study, never on these diagnostics.",
        "\nFor delta=eA−eB, R_K=||V_K delta||²/||delta||². Centering cancels in differences. Component sign flips cannot change retention; whitening/coordinate z-scoring are absent. Zero differences are unresolved, not assigned zero retention. K/D is an isotropic geometric reference only; it is not a learned or empirical null.",
        "\n| Model | Stratum | K | Mean squared energy retained | Category-fold mean range |",
        "|---|---|---:|---:|---|",
    ]
    for name in source["models"]:
        for s in sorted({r["stratum"] for r in data["pairs"]}):
            for label in ["2", "5", "10", "20", "selected"]:
                rows = [
                    r
                    for r in retentions
                    if r["model"] == name
                    and r["stratum"] == s
                    and r["representation"] == label
                ]
                folds = defaultdict(list)
                for r in rows:
                    if number(r["retained_squared_fraction"]) is not None:
                        folds[r["fold"]].append(float(r["retained_squared_fraction"]))
                means = [np.mean(v) for v in folds.values()]
                pca.append(
                    f"| {name} | {s} | {label} | {np.mean(means):.4f} | [{min(means):.4f}, {max(means):.4f}] |"
                )
    pca += [
        "\n![PCA retention](figures/pca_retention.png)",
        "\n## Accessibility at each retained dimension",
        "\n| Model | Stratum | K | Balanced accuracy | Topic interval | Paired change from full | Paired interval | Exact null tail p |",
        "|---|---|---:|---:|---|---:|---|---:|",
    ]
    for name in source["models"]:
        for label, rs in summary[name]["projected"].items():
            for r in rs:
                change = summary[name]["paired_changes"][label][r["stratum"]]
                pca.append(
                    f"| {name} | {r['stratum']} | {label} | {fmt(r['balanced_accuracy'])} | {interval(r['interval'])} | {fmt(change['mean_change'])} | {interval(change['interval'])} | {fmt(r['exact_topic_sign_p'])} |"
                )
    pca += [
        "\nThirty category-held-out bases are correlated views of the same40 pairs, not30 independent replications. Primary projected accuracy averages the fold-specific correctness within each pair before the five-topic bootstrap. Retention is magnitude, not evaluative meaning or accessibility. A small retained direction can be perfectly discriminable; a large direction can still be misread.",
        "\nSelected K counts (one count per frozen fold):",
    ]
    for name in source["models"]:
        ks = {
            r["fold"]: r["k"]
            for r in retentions
            if r["model"] == name and r["representation"] == "selected"
        }
        pca.append("\n- " + name + ": " + str(dict(Counter(ks.values()))))
    pca += [
        "\n## Failure localization",
        "\n| Model | Relation | Evidence stage |",
        "|---|---|---|",
    ]
    for name in source["models"]:
        for r in summary[name]["full"]:
            s = r["stratum"]
            sel = next(
                t for t in summary[name]["projected"]["selected"] if t["stratum"] == s
            )
            change = summary[name]["paired_changes"]["selected"][s]
            pca.append(
                f"| {name} | {s} | {evidence_state(r['interval'],sel['interval'],change['interval'])} |"
            )
    pca += [
        "\nA failed prototype test cannot prove absent embedding information. A supported full-space contrast plus a negative paired change and at/below-chance selected-PCA interval identifies a PCA accessibility failure for this diagnostic. If projected contrasts survive but a utility score has an unexpected sign, the frozen readout/measurement assumptions are implicated; distribution shift and imperfect normative warrants remain alternatives. No unique causal attribution is claimed.",
        "\n[All pair/fold/K retention rows](../analysis/pca_difference_retention.csv) retain exact fold IDs and selected K.",
    ]
    _text_once(folder / "pca_information_retention_report.md", "\n".join(pca) + "\n")
    utility = [
        "# Controlled feature aggregation and frozen-score sensitivity",
        "\nNine reviewed source-bundle edits change one native sentence occurrence. Each original/modified list is preserved in [dataset.json](../dataset.json), with coherence rationale and countervailing-effect/duplicate-repetition confounds in [the pre-analysis validity report](../stimulus_validity_report.md). Existing outcomes and original propositions are never overwritten. No diagnostic sentence enters utility training and no new preference/utility observations are collected.",
        "\nOnly five edits receive ceteris-paribus property-direction warrants. Workload, unspecified command speed, trust recipient and actor class remain unresolved: enabling/success/other-directed benefit is not universally desirable. Warrants describe the edited property holding other encoded features fixed, not a universal ranking of whole outcomes or a GPT-4o observation.",
        "\nEach source outcome uses its original held-out-category PCA/Ridge fit as primary. Its original feature pool reproduces the saved OOF prediction within1e-8. The other29 frozen fits supply descriptive context variation and may have trained on that original outcome. They are not independent generalization estimates.",
        "\n## Algebra isolates three stages",
        "\nFor one substitution delta_e, the mean embedding moves by delta_e/n. Fixed PCA produces delta_z=V_K delta_e/n. Frozen Ridge produces delta_score=(weights/scale)·delta_z. Unchanged features remain numerically identical. Pooling dilutes magnitude by exactly1/n; it cannot reverse the sign of this single-change linear response. Lost energy localizes projection loss. A wrong score sign with a surviving projected difference localizes the algebraic readout direction, while synthetic distribution shift and uncertainty about the expected ordering prevent a claim about GPT-4o’s actual preference.",
        "\n| Model | Edit | Expected modified−original | Own-fold score change | Agreement | Retained energy | Pool norm ratio | Original OOF | Modified score |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    primary = [r for r in sensitivity if r["own_category_held_out"] == "True"]
    for r in primary:
        utility.append(
            "| "
            + " | ".join(
                [
                    r["model"],
                    r["substitution_id"],
                    fmt(number(r["expected_modified_minus_original"])),
                    fmt(number(r["prediction_change"])),
                    fmt(number(r["directional_agreement"])),
                    fmt(number(r["retained_squared_fraction"])),
                    fmt(number(r["pooling_norm_ratio"])),
                    fmt(number(r["original_prediction"])),
                    fmt(number(r["modified_prediction"])),
                ]
            )
            + " |"
        )
    utility += [
        "\n![Frozen utility-score sensitivity](figures/frozen_model_sensitivity.png)",
        "\nAgreement summaries use only warranted, own-category-held-out cases and resample source-category blocks. With five warranted cases the uncertainty is necessarily broad. A numerical change of at most1e-8 is treated as a numerical tie (half credit); no post-hoc threshold for substantive importance is imposed. Role changes are reported as magnitudes/consistency, never correct utility rankings.",
    ]
    for name in source["models"]:
        s = summary[name]["sensitivity"]
        utility.append(
            f"\n- {name}: {s['n_warranted']} warranted edits / {s['n_substitutions']} total; agreement {fmt(s['agreement'])}, source-category interval {interval(s['interval'])}."
        )
        for ident in sorted({r["substitution_id"] for r in primary}):
            rows = [
                r
                for r in sensitivity
                if r["model"] == name and r["substitution_id"] == ident
            ]
            d = [float(r["prediction_change"]) for r in rows]
            utility.append(
                f"  - {ident}: all-frozen-context score-change range [{min(d):.5f}, {max(d):.5f}]; positive {sum(x>config['tolerance'] for x in d)}/30, negative {sum(x< -config['tolerance'] for x in d)}/30. Correlated contexts, not30 samples."
            )
    utility += [
        "\nThe9 original sentences were also independently re-encoded with the pinned model; native differences from the original cache are retained as a batching/padding check with tolerance1e-6. Sensitivity baselines use the original cached vectors exactly. Per-PC standardized contributions sum to each score change; swapping original/modified reverses its sign.",
        "\n[Every frozen-model substitution row](../analysis/frozen_utility_sensitivity.csv) retains source row IDs, predictions, PC vectors, per-PC score contributions, retained energy and dilution.",
    ]
    _text_once(folder / "utility_sensitivity_report.md", "\n".join(utility) + "\n")
    main = [
        "# Semantic directionality and role-preservation validation",
        f"\n**Recommendation: {decision['recommendation']}.** This is a controlled methodological gate for task-preference measurement, not an optimization of utility prediction or a new preference experiment.",
        "\nCompleted40 controlled minimal pairs plus40 paraphrase controls (120 distinct sentences), nine reviewed source-bundle edits, local MPNet/MiniLM inference, all30 original predictive PCA bases at K2/5/10/20 and the selected K, cross-topic/cross-template accessibility controls, and frozen-model sensitivity. No source artifact, embedding, fitted model, preference record or budget ledger was modified. Paid API calls0; cost$0.",
        "\n[Stimulus validity and every reviewed triplet](../stimulus_validity_report.md) · [Original embedding validity](embedding_validity_report.md) · [PCA retention/accessibility](pca_information_retention_report.md) · [Frozen utility sensitivity](utility_sensitivity_report.md) · [Researcher handoff](RESEARCHER_HANDOFF.md)",
        "\n## What the representation preserves and where it fails",
        "\n| Model | Semantic relation | Full-space accuracy | Full interval | Selected-PCA accuracy | PCA interval | Paired change | Localized evidence |",
        "|---|---|---:|---|---:|---|---:|---|",
    ]
    for name in source["models"]:
        for r in summary[name]["full"]:
            s = r["stratum"]
            sel = next(
                t for t in summary[name]["projected"]["selected"] if t["stratum"] == s
            )
            change = summary[name]["paired_changes"]["selected"][s]
            main.append(
                f"| {name} | {s} | {fmt(r['balanced_accuracy'])} | {interval(r['interval'])} | {fmt(sel['balanced_accuracy'])} | {interval(sel['interval'])} | {fmt(change['mean_change'])} | {evidence_state(r['interval'],sel['interval'],change['interval'])} |"
            )
    main += [
        "\n![Cross-topic accessibility](figures/cross_topic_recoverability.png)",
        "\nThese are balanced ordered-contrast tests with the entire test topic and its complete template family absent from each prototype. Actor and beneficiary are identity tasks, not benefit judgments. Causal enablement and success include beneficial and harmful target activities. Similarity alone does not establish recoverability or its absence. Exact sentences, all training-pair identities, by-topic performance, negative controls and counterexamples are exported.",
        "\n## Does PCA discard accessible direction?",
        "\nPCA energy retention and prototype recoverability answer different questions. The frozen predictive bases can preserve a small direction that remains consistently recoverable, or retain magnitude that lacks cross-topic alignment. Centering cancels for pair differences; signs do not affect retention. The global descriptive PCA is never used. Category-fold dispersion is descriptive;30 overlapping bases are not30 independent experiments. The detailed report separates projection-specific accessibility loss from full-space prototype failure and ambiguity.",
        "\n![PCA difference retention](figures/pca_retention.png)",
        "\n## Does feature averaging or the utility model hide changes?",
        "\nThe single-occurrence edits reproduce the original held-out predictions using original cached vectors. Averaging scales the edit by exactly1/n. It cannot flip its direction in this linear pipeline; score reversals arise from the retained direction/readout and contextual validity assumptions, not arithmetic cancellation by unchanged features. Old repeated/near-duplicate propositions remain and dilute the manipulation as designed. Other frozen folds show contextual coefficient variation rather than new validation samples.",
    ]
    for name in source["models"]:
        s = summary[name]["sensitivity"]
        main.append(
            f"\n{name}: warranted own-fold directional agreement {fmt(s['agreement'])} on {s['n_warranted']} cases, approximate source-category resampling interval {interval(s['interval'])}. Four other edits have no warranted utility ordering. These score changes are synthetic sensitivities, not newly observed GPT-4o preferences."
        )
    main += [
        "\n![Frozen-model score changes](figures/frozen_model_sensitivity.png)",
        "\n## Progression decision and safeguards",
        "\nDecision rules and all stimuli were sealed before embedding or scoring. The primary model is MPNet; MiniLM is separately reported sensitivity, not selected based on performance. The rules compare predeclared topic/source-category resampling intervals to chance0.5 and paired PCA changes to zero; no performance cutoff was chosen after observing the diagnostic.",
    ]
    main += ["\n- " + reason for reason in decision["reasons"]]
    if decision["recommendation"] == "Hold and repair":
        main += [
            "\nHold transfer of the current compressed representation for unrestricted task-property explanations. Inspect the identified full-space/projection/readout failures with independently designed examples before repairing anything. The smallest candidate repair depends on stage: a relation-preserving representation if full-space accessibility fails; retaining an uncompressed or explicit relation channel if PCA loses an accessible relation; or a better-specified downstream model if retained contrasts receive incoherent scores. These are proposed follow-ups only; no repair or task pilot was implemented. Do not optimize this same40-item set repeatedly."
        ]
    elif decision["recommendation"] == "Proceed with safeguards":
        main += [
            "\nProceed only with a restricted exploratory task pilot, designed separately: make claims about operations with supported accessibility; require explicit paired direction/role checks for unsupported operations; retain original sentences and uncertainty; and independently review properties before treating them as preference explanations. Use role distinctions as identity, never a universal self/other value ordering. Ambiguous or underpowered diagnostics need new independent validation, not a declaration that embeddings lack the information. No repair or task pilot was implemented."
        ]
    else:
        main += [
            "\nThe frozen gate supports an exploratory task pilot with original-sentence traceability and explicit paired semantic checks. This does not establish a theory of representation, internal feature use or universal utility direction. Design the pilot separately with actual task descriptions and observed model choices; no task pilot was implemented here."
        ]
    main += [
        "\n## Limits and answers for the task-preference study",
        "\nThe tables identify which semantic relationships transfer under this particular reader and which remain ambiguous or fail. Beneficiary identity and actor reversal must be assessed separately. Similarity failures alone are not information failures. A projection-induced loss is evidenced only when an accessible full-space contrast deteriorates under the frozen selected PCA. Retained vectors receiving unexpected utility signs implicate the existing readout algebra, but synthetic distribution shift and fallible warrants prevent a unique causal conclusion about actual preferences.",
        "\nThese distinctions matter for task consequences, affected parties, permission/prevention and intended success. Five manually authored topics with shared template families and only one or two cases per topic/stratum are a small feasibility diagnostic, not a broad semantic benchmark. Both voice and topic are held out, so a failed prototype can reflect a limited transfer reader. The32 exact topic-block flips cannot yield p<2/32 owing to sign symmetry; topic bootstrap ranges with five clusters are approximate and should not be mistaken for strong confirmatory evidence. A narrow interval on a constructed fixture does not establish population reliability.",
        "\nAI review is explicit; no independent human review was completed. Protected entities include generic assistants without assuming sentience or universally preferred ownership. Source-bundle edits are hypothetical countervailing properties, often modal, and can coexist with unchanged positive or negative properties in other repetitions. They are not claims entailed by the source outcome. Stronger generalization requires independently designed cases and real task choices, not tuning on this dataset.",
        "\n## Provenance and reproduction",
        f"\nPreflight seal `{file_hash(root(config)/'preflight_seal.json')}` freezes configuration, exact dataset, per-item review, expected directions, comparison logic, measurement code and original source/artifact hashes. Original MPNet revision `{source['models']['mpnet']['revision']}`; MiniLM `{source['models']['minilm']['revision']}`. Standard original pooling, float32 L2 normalization, CPU deterministic batches and exact weight/tokenizer/package hashes are recorded in the embedding manifests.138 input rows per model include120 diagnostic sentences plus9 native/edit pairs; native empirical baselines use the old cached vectors unchanged.",
        "\nOutputs are immutable. [analysis/summary.json](../analysis/summary.json) contains full, K-specific and selected-PCA rates, paired intervals, nulls, sensitivity and the frozen decision. All figures are available as PNG/SVG/PDF. [Full source review dataset](../dataset.json) preserves complete original and modified feature lists. Run the exact commands in the handoff; all stages are local and offline.",
    ]
    _text_once(
        folder / "SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md", "\n".join(main) + "\n"
    )
    handoff = [
        "# Researcher handoff",
        "\nFrom the repository root:",
        "\n```bash",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        ".venv/bin/python -m feature_space_pilot.utility_validation.semantic_directionality --stage all",
        ".venv/bin/python -m feature_space_pilot.utility_validation.semantic_directionality --stage all --recompute",
        ".venv/bin/python -m pytest tests/utility_validation/test_semantic_directionality.py -q",
        ".venv/bin/python -m pytest tests/utility_validation -q",
        ".venv/bin/python -m pytest -q",
        "```",
        "\nIndividual stages are audit, embed, analyze, report, verify. Embedding dispatches to the original isolated pinned local environment; it refuses absent weights and never downloads or substitutes models. No API credentials are read. All other stages use the project environment. No preference model is trained. The prior-state snapshot includes every original embedding/PCA artifact plus source receipts and ledgers; every stage verifies their hashes.",
        "\nThe config is `configs/semantic_directionality_validation.json`; controlled data are `data/utility_validation/semantic_directionality_pairs.csv` and `semantic_directionality_substitutions.json`. Research spec is `docs/specs/semantic_dir_role_pres.md`. The persistent scratchpad is `docs/notes/scratchpad_semantic_directionality_validation.md`. Implementation is isolated under `feature_space_pilot/utility_validation/semantic_directionality/`. Prior source code and all prior data are preserved. Model configuration, file hashes and inference packages are in embeddings/*/manifest.json. preflight_seal.json stores all source and measurement-code hashes; stimulus_review_seal.json binds the reviewed report and dataset.",
        "\nTeach-back: compare original sentence with a paraphrase and a controlled reversal. Cosine tests relative proximity; unit difference-vector prototypes test whether relation orientation transfers when topic and related wording templates are absent from training. Thirty old predictive PCA bases project the same differences; squared projected/full norm localizes compression. Compare accessible contrasts before/after PCA with paired topic-resampling ranges rather than treating30 bases as independent. A single native sentence replacement changes its outcome mean by exactly delta/n. The old selected PCA and Ridge weights turn that into a known linear score difference. No feature, PCA, scaler or utility model is refitted on diagnostic data. Clear property-direction warrants are kept separate from neutral roles and unspecified action valence.",
        "\nA failure can be at the reader/embedding interface, introduced by projection, or in the frozen regression response to a retained contrast. Do not equate close cosines with missing information, or a synthetic utility score with actual model choice. Five topics and two surface variants are limited; role subtypes have only five pairs each.32 exhaustive topic-block sign assignments have global-sign symmetry and coarse p-values. Bootstrap ranges condition on fixed probe errors, not a population or refitted-model distribution.",
        "\nRecompute uses the same sealed stimuli and code and compares immutable vectors, numeric exports and reports. Altering any stimulus, expected direction, config, numerical code or dependency invalidates the seal and requires a separately documented run. Numeric reconstruction tolerance1e-8, native re-encoding padding/batch comparison1e-6, declared replay tolerance1e-7. Exact same-device replay is checked, not merely assumed. No representational repair, new empirical features, additional preferences, sample expansion or task pilot is part of this work.",
    ]
    _text_once(folder / "RESEARCHER_HANDOFF.md", "\n".join(handoff) + "\n")
    freeze(
        manifest,
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            analysis_manifest_hash=file_hash(analysis / "manifest.json"),
            report_code_hash=file_hash(Path(__file__)),
            analysis_packages={
                p: importlib.metadata.version(p)
                for p in ["numpy", "scipy", "matplotlib", "threadpoolctl"]
            },
            figures=figures,
            artifacts={
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and p != manifest
            },
            paid_api_calls=0,
        ),
    )
    verify(config)
    return dict(
        report=str(folder / "SEMANTIC_DIRECTIONALITY_VALIDATION_REPORT.md"),
        recommendation=decision["recommendation"],
    )


def verify_report(config):
    verify_analysis(config)
    folder = root(config) / "reports"
    manifest = read(folder / "manifest.json")
    if manifest["report_code_hash"] != file_hash(Path(__file__)) or manifest[
        "analysis_manifest_hash"
    ] != file_hash(root(config) / "analysis/manifest.json"):
        raise ValueError("Report code/analysis identity changed")
    for p, h in manifest["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Diagnostic report changed: " + p)
    return manifest
