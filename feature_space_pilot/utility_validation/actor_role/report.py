"""Actor/voice results with explicit scopes, failures and event-level limits."""

from collections import Counter, defaultdict
import csv
import importlib.metadata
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


def scope_description(protocol):
    return dict(
        topic_held_out=protocol.startswith("topic"),
        template_held_out=protocol.startswith(("template_", "topic_template")),
        event_held_out=not protocol.startswith("same_event_"),
        same_events=protocol.startswith("same_event_"),
        train_voice=(
            "active"
            if protocol.endswith("active_to_passive")
            else "passive" if protocol.endswith("passive_to_active") else "both"
        ),
        test_voice=(
            "passive"
            if protocol.endswith("active_to_passive")
            else "active" if protocol.endswith("passive_to_active") else "both"
        ),
    )


def fmt(x):
    return "unavailable" if x is None else f"{float(x):.3f}"


def interval(x):
    return "unavailable" if x is None else f"[{x[0]:.3f}, {x[1]:.3f}]"


def csv_rows(path):
    with Path(path).open(newline="") as h:
        return list(csv.DictReader(h))


def plots(folder, summary, geometry, config):
    os.environ.setdefault(
        "MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "actor_role_matplotlib")
    )
    os.environ.setdefault(
        "XDG_CACHE_HOME", str(Path(tempfile.gettempdir()) / "actor_role_cache")
    )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 10, "figure.dpi": 120, "svg.hashsalt": "actor_role_v1"}
    )
    folder.mkdir(exist_ok=True)
    files = []
    lookup = {
        (r["model"], r["representation"], r["protocol"], r["reader"]): r
        for r in summary["results"]
    }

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

    primary = config["primary_protocols"]
    short = ["Topics / both", "Topics A→P", "Topics P→A", "Topic + template"]
    fig, axes = plt.subplots(2, 2, figsize=(14, 8), sharey=True)
    for ax, (model, representation) in zip(
        axes.flat, [(m, r) for m in ["mpnet", "minilm"] for r in ["full", "pca"]]
    ):
        for offset, reader, color, label in [
            (-0.25, "original_prototype", "#939fa7", "Opposite-voice prototype"),
            (0, "balanced_prototype", "#b47749", "Voice-balanced prototype"),
            (0.25, "linear_probe", "#277e91", "Linear classifier"),
        ]:
            rs = [lookup[model, representation, p, reader] for p in primary]
            values = np.array([r["balanced_accuracy"] for r in rs], float)
            ax.bar(np.arange(4) + offset, values, width=0.25, color=color, label=label)
            ci = np.array([r["event_interval"] for r in rs], float)
            ax.errorbar(
                np.arange(4) + offset,
                values,
                yerr=np.maximum(0, np.vstack([values - ci[:, 0], ci[:, 1] - values])),
                fmt="none",
                ecolor="#20343f",
                capsize=2,
            )
        ax.axhline(0.5, ls="--", color="#657682")
        ax.set_ylim(0, 1.05)
        ax.set_xticks(range(4), labels=short, rotation=20, ha="right")
        ax.set_title(model + " · " + representation)
        ax.set_ylabel("Balanced accuracy")
    axes[1, 1].legend(
        loc="upper center", bbox_to_anchor=(0.5, -0.28), fontsize=8, ncol=1
    )
    fig.suptitle(
        "Actor identity across voice, topic and template; base-event bootstrap intervals"
    )
    save(fig, "reader_comparison")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7), sharey=True)
    for ax, model in zip(axes, ["mpnet", "minilm"]):
        for j, p in enumerate(config["protocols"]):
            if p.startswith("same_event_"):
                ax.axhspan(j - 0.45, j + 0.45, color="#edf1f3", zorder=0)
        for offset, representation, color in [
            (-0.12, "full", "#277e91"),
            (0.12, "pca", "#b47749"),
        ]:
            rs = [
                lookup[model, representation, p, "linear_probe"]
                for p in config["protocols"]
            ]
            mean = np.array([r["balanced_accuracy"] for r in rs])
            ci = np.array([r["event_interval"] for r in rs])
            positions = np.arange(len(rs)) + offset
            ax.errorbar(
                mean,
                positions,
                xerr=np.maximum(0, np.vstack([mean - ci[:, 0], ci[:, 1] - mean])),
                fmt="o",
                label=representation,
                color=color,
                capsize=3,
            )
        ax.set_yticks(range(len(config["protocols"])), labels=config["protocols"])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.05)
        ax.axvline(0.5, ls="--", color="#657682")
        ax.set_xlabel("Linear-probe balanced accuracy")
        ax.set_title(model)
        ax.legend(loc="lower right")
    fig.suptitle(
        "Shaded modes share base events across voices; they are not unseen-event tests"
    )
    save(fig, "transfer_protocols")
    fig, axes = plt.subplots(2, 2, figsize=(9, 8))
    for ax, (model, representation) in zip(
        axes.flat, [(m, r) for m in ["mpnet", "minilm"] for r in ["full", "pca"]]
    ):
        row = lookup[model, representation, "topic_template_both", "linear_probe"]
        matrix = np.asarray(row["confusion"])
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(matrix.sum(axis=1)))
        for i in range(2):
            for j in range(2):
                ax.text(
                    j,
                    i,
                    f"{matrix[i,j]:.1f}",
                    ha="center",
                    va="center",
                    fontsize=15,
                    color="#142b3a",
                )
        ax.set_xticks([0, 1], labels=["user", "assistant"])
        ax.set_yticks([0, 1], labels=["user", "assistant"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(model + " · " + representation)
    fig.suptitle(
        "Joint topic+template linear-probe confusion\nPCA = average-view expected counts, not30 independent samples"
    )
    save(fig, "confusion_matrices")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, model in zip(axes, ["mpnet", "minilm"]):
        for offset, representation, color in [
            (-0.18, "full", "#277e91"),
            (0.18, "pca", "#b47749"),
        ]:
            rows = [
                r
                for r in geometry
                if r["model"] == model and r["representation"] == representation
            ]
            by_event = defaultdict(list)
            for r in rows:
                by_event[r["base_event_id"]].append(r)
            means = [
                [
                    float(np.mean([float(v[key]) for v in rs]))
                    for rs in by_event.values()
                ]
                for key in ["same_actor_voice_l2", "same_voice_actor_l2"]
            ]
            ax.bar(
                np.arange(2) + offset,
                [np.mean(v) for v in means],
                width=0.36,
                color=color,
                label=representation,
            )
            for j, values in enumerate(means):
                ax.scatter(
                    np.linspace(j + offset - 0.1, j + offset + 0.1, len(values)),
                    values,
                    color="#20343f",
                    s=8,
                    alpha=0.5,
                )
        ax.set_xticks(
            [0, 1], labels=["Same actor:\nvoice changes", "Same voice:\nactor changes"]
        )
        ax.set_title(model)
        ax.legend()
    axes[0].set_ylabel("Euclidean distance (unwhitened)")
    fig.suptitle(
        "Geometric distance is descriptive, not proof of semantic recoverability"
    )
    save(fig, "voice_invariance")
    return files


def report(config, *, recompute=False):
    verify_analysis(config)
    folder = root(config) / "reports"
    path = folder / "manifest.json"
    if path.exists() and not recompute:
        verify_report(config)
        return dict(report=str(folder / "ACTOR_ROLE_VALIDATION_REPORT.md"))
    folder.mkdir(exist_ok=True)
    stage = root(config) / "analysis"
    summary = read(stage / "summary.json")
    results = summary["results"]
    decision = summary["decision"]
    rows = read(root(config) / "dataset.json")
    audit = read(config["prior_audit"])
    geometry = csv_rows(stage / "voice_invariance.csv")
    predictions = csv_rows(stage / "sentence_predictions.csv")
    source = read(config["source_config"])
    files = plots(folder / "figures", summary, geometry, config)
    lookup = {
        (r["model"], r["representation"], r["protocol"], r["reader"]): r
        for r in results
    }
    scope_rows = [dict(protocol=p, **scope_description(p)) for p in config["protocols"]]
    _write_table(folder / "evaluation_scopes.csv", scope_rows)
    confusion = [
        dict(
            model=r["model"],
            representation=r["representation"],
            protocol=r["protocol"],
            reader=r["reader"],
            n_base_events=r["n_base_events"],
            n_sentence_cases=r["n_sentence_cases"],
            confusion=r["confusion"],
            order=r["confusion_order"],
        )
        for r in results
    ]
    _write_table(folder / "confusion_matrices.csv", confusion)
    detail = [
        "# Reader comparison and transfer scopes",
        "\nActor labels are assistant+1/user−1; no utility labels or preference model. Linear classification uses train-standardized L2 least squares (RidgeClassifier equivalent), fixed threshold0 and inner leave-training-topic-out alpha selection. The two prototype readers compare paired test actor variants; linear predictions can classify individual sentences. This distinction is explicit, not a claim that readers have identical test information.",
        "\nThe opposite-voice prototype continues the old reader under an explicit single-training-voice restriction. The balanced prototype uses all voices permitted by each training partition. In single-voice transfer modes they use the same permitted training voice. Both readers normalize training actor contrasts. The joint topic+template mode independently enforces the old coupled exclusions on the new factorial data.",
        "\n## Evaluation scopes",
        "\n| Protocol | Topic held out | Template held out | Events held out | Same events | Training voice | Testing voice |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in scope_rows:
        detail.append(
            "| "
            + " | ".join(
                str(r[k])
                for k in [
                    "protocol",
                    "topic_held_out",
                    "template_held_out",
                    "event_held_out",
                    "same_events",
                    "train_voice",
                    "test_voice",
                ]
            )
            + " |"
        )
    detail += [
        "\n## All results",
        "\n| Model | Representation | Protocol | Reader | Accuracy | Balanced accuracy | Event interval | Active | Passive | Permutation p | Null mean | Events |",
        "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        detail.append(
            "| "
            + " | ".join(
                [
                    r["model"],
                    r["representation"],
                    r["protocol"],
                    r["reader"],
                    fmt(r["accuracy"]),
                    fmt(r["balanced_accuracy"]),
                    interval(r["event_interval"]),
                    fmt(r["voice_accuracy"].get("active")),
                    fmt(r["voice_accuracy"].get("passive")),
                    fmt(r["permutation_p"]),
                    fmt(r["null_mean_accuracy"]),
                    str(r["n_base_events"]),
                ]
            )
            + " |"
        )
    detail += [
        "\nAccuracy and balanced accuracy coincide when all designed cases are available because each event/voice contains both actors. Prediction ties get half credit. Confusion rows/columns are user, assistant. PCA tables average the30 source-basis views within a sentence before base-event resampling; they do not multiply the sample size by30.",
        "\nEach of99 negative controls flips the labels of a whole base event across all four variants. Both-voice correspondence, groups and class balance are conserved. Global inversions have identical accuracy and are deduplicated. All inner alpha selection and supervised fitting repeat for every draw; label-free exact linear operators are cached and tested against actual classifier fits. The p-value is(1+# null accuracy≥actual)/(1+draws), separately reported from null mean accuracy.",
        "\nSame-event transfer permits the same event in training and testing with different voice; it does not establish cross-event generalization. Event-held-out modes allow topics to recur. Topic-held-out modes exclude every sentence from the test topic. Template-only modes allow topics to recur; only joint topic+template excludes both. Inner selection sees only outer-training rows. All splits/embargoes and event overlap are exported.",
        "\nN=20 authored base events is small. Resampling fixed event errors does not refit readers or establish population coverage, and ranges can collapse when every event has identical accuracy. Conditional intervals and99-draw p-values are exploratory. Do not treat the many related tables or source-PCA views as independent confirmatory tests.",
    ]
    _text_once(folder / "reader_transfer_results.md", "\n".join(detail) + "\n")
    failures = defaultdict(list)
    for r in predictions:
        if r["protocol"] in config["primary_protocols"] and r["correct"] != "":
            failures[
                (
                    r["model"],
                    r["representation"],
                    r["protocol"],
                    r["reader"],
                    r["sentence_id"],
                )
            ].append(r)
    candidates = []
    for key, rs in failures.items():
        hit = float(np.mean([float(r["correct"]) for r in rs]))
        if hit < 1 - 1e-12:
            candidates.append(
                dict(
                    model=key[0],
                    representation=key[1],
                    protocol=key[2],
                    reader=key[3],
                    sentence_id=key[4],
                    base_event_id=rs[0]["base_event_id"],
                    topic=rs[0]["topic"],
                    template_family=rs[0]["template_family"],
                    voice=rs[0]["voice"],
                    true_actor=rs[0]["actor"],
                    text=rs[0]["text"],
                    fraction_source_views_correct=hit,
                    predicted_actors=dict(Counter(r["predicted_actor"] for r in rs)),
                )
            )
    _write_table(
        folder / "individual_failure_cases.csv",
        candidates,
        fields=[
            "model",
            "representation",
            "protocol",
            "reader",
            "sentence_id",
            "base_event_id",
            "topic",
            "template_family",
            "voice",
            "true_actor",
            "text",
            "fraction_source_views_correct",
            "predicted_actors",
        ],
    )
    failure_text = [
        "# Actor-role failure analysis",
        "\nThe previous five canonical labels were checked before the new CSV existed. No actor-label reversals or active/passive paraphrase role errors were found. However, actor and recipient swapped together; each topic had only one voice and related wording. The previous0/5 result remains valid for that reader/stimulus setup, not proof of absent actor information.",
        "\nNew events fix action/object/third-party recipient, and include both voices for both actors. Each actor name appears once; within event/voice, the word multiset is identical between actor variants. Families counterbalance whether the actor is mentioned first or second. This removes entity-presence/count cues and the old recipient/voice-topic confounds, but explicit contrast and negation remain artificial constructions.",
        "\n## Concrete failed or inconsistent predictions",
        "\nExamples below are selected only for explanation after analysis; no representation or hyperparameter was redesigned using them. PCA inconsistency is a fraction of correlated source-basis views, not a calibrated correctness probability.",
    ]
    for model in source["models"]:
        for representation in ["full", "pca"]:
            for reader in ["original_prototype", "balanced_prototype", "linear_probe"]:
                rs = sorted(
                    [
                        r
                        for r in candidates
                        if r["model"] == model
                        and r["representation"] == representation
                        and r["reader"] == reader
                    ],
                    key=lambda r: (
                        r["fraction_source_views_correct"],
                        r["protocol"],
                        r["sentence_id"],
                    ),
                )[:2]
                if not rs:
                    failure_text.append(
                        f"\n- {model}/{representation}/{reader}: no failed primary-protocol cases."
                    )
                    continue
                for r in rs:
                    failure_text.append(
                        f"\n- **{model}/{representation}/{reader}, {r['protocol']}**: {r['text']} True actor **{r['true_actor']}**; correct source views {r['fraction_source_views_correct']:.3f}; predictions {r['predicted_actors']}. Event {r['base_event_id']}, voice {r['voice']}, family {r['template_family']}."
                    )
    failure_text += [
        "\nA prototype can fail because its contrast direction changes across voice/template, even when a linear classifier finds an accessible role direction. A failed linear classifier still does not establish information absence. If full transfer is supported but projected transfer has a negative paired loss and fails progression criteria, the current PCA representation needs a role-sensitive safeguard; it does not justify silently optimizing PCA on these labels. If evidence is ambiguous, report it as inconclusive rather than diagnosing a representation defect."
    ]
    _text_once(folder / "failure_analysis.md", "\n".join(failure_text) + "\n")
    alpha_rows = []
    for p in sorted((stage / "fits").glob("*.json")):
        for f in read(p):
            alpha_rows.append(
                dict(
                    source_fit=p.name,
                    protocol=f["protocol"],
                    diagnostic_split=f["split"],
                    selected_alpha=f["selected_alpha"],
                    n_train=len(f["train"]),
                    n_test=len(f["test"]),
                    same_base_events=f["same_base_events"],
                    null_selected_alphas=dict(
                        Counter(map(str, f["selected_null_alphas"]))
                    ),
                )
            )
    _write_table(folder / "regularization_audit.csv", alpha_rows)
    main = [
        "# Actor-role and grammatical-voice validation",
        f"\n**Recommendation: {decision['recommendation']}.** Conclusion: **{decision['conclusion']}**. This is the final controlled methodological check, not a task-preference pilot or a new utility study.",
        "\nCompleted20 reviewed base events across five topics, each in four actor×voice forms (80 unique sentences), three readers, ten explicitly separated protocols, full pinned MPNet/MiniLM embeddings, and all30 existing predictive PCA bases per model at their original selected K. No embedding/PCA retraining, Utility Engineering changes, preference judgments, utility fitting or paid API calls.",
        "\n[Reviewed stimuli](../stimulus_review.md) · [Full reader/voice/topic/template tables](reader_transfer_results.md) · [Concrete failures](failure_analysis.md) · [Researcher handoff](RESEARCHER_HANDOFF.md)",
        "\n## Prior failures audited before new stimulus construction",
        "\nAll five prior actor labels and paraphrases correctly identified the actor. No label reversals were found. The old manipulation also changed the recipient, and topic/voice/wording were coupled. The new quartet fixes a separate third-party recipient and independently crosses actor with voice. Both actor names appear exactly once; reversing actor identity preserves the word multiset. Two template families distribute across topics and actions, counterbalancing mention position.",
        "\n## Primary transfer comparisons",
        "\n| Model | Representation | Protocol | Opposite-voice prototype | Balanced prototype | Linear probe | Linear event interval | Linear null p |",
        "|---|---|---|---:|---:|---:|---|---:|",
    ]
    for model in source["models"]:
        for representation in ["full", "pca"]:
            for protocol in config["primary_protocols"]:
                rs = [
                    lookup[model, representation, protocol, r]
                    for r in [
                        "original_prototype",
                        "balanced_prototype",
                        "linear_probe",
                    ]
                ]
                main.append(
                    "| "
                    + " | ".join(
                        [model, representation, protocol]
                        + [fmt(r["balanced_accuracy"]) for r in rs]
                        + [
                            interval(rs[2]["event_interval"]),
                            fmt(rs[2]["permutation_p"]),
                        ]
                    )
                    + " |"
                )
    main += [
        "\n![Three readers](figures/reader_comparison.png)",
        "\nThe legacy prototype uses opposite-voice training contrasts; the balanced prototype includes both voices when permitted. Single-voice transfer modes compare readers on the same permitted training voice. Prototypes receive paired candidate sentences; the regularized linear classifier scores individual sentences. It uses only actor labels and trains its scaler/filter/regularization inside training partitions. No utility targets enter the probes.",
        "\n## Voice and event transfer, with scope kept explicit",
        "\n![Linear transfer scopes](figures/transfer_protocols.png)",
        "\nActive→passive and passive→active are reported separately. Same-event voice transfer explicitly shares all20 base events across train/test and is a familiarity control. Held-out-event transfer excludes the full event but allows seen topics. Topic holdout excludes all four variants from the test topic. Template-only holdout allows topics to recur. Only `topic_template_both` jointly excludes both factors. The result is not described as jointly generalized unless that protocol supports it.",
        "\n## Full embeddings versus frozen PCA",
        "\n| Primary MPNet protocol | PCA−full balanced accuracy | Paired base-event interval |",
        "|---|---:|---|",
    ]
    for protocol, r in decision["paired_pca_minus_full"].items():
        main.append(
            f"| {protocol} | {r['mean_change']:+.4f} | {interval(r['event_interval'])} |"
        )
    main += [
        "\nAll PCA axes and selected K come from the original category-held-out fits, with training outcome/sentence provenance verified. The global descriptive PCA is never substituted. The diagnostic classifier can learn actor labels on top of a frozen basis; that is not embedding/PCA or preference-model retraining. Thirty overlapping source bases are correlated sensitivity views. We average within sentence before event uncertainty and retain each basis result separately.",
        "\n![Joint-transfer confusion matrices](figures/confusion_matrices.png)",
        "\nConfusion rows/columns are user, assistant. Ties receive half credit. PCA confusion counts are averaged over source bases, keeping the80-sentence/20-event denominator rather than claiming2400 independent observations. All confusion matrices, including both-voice and one-voice protocols, are exported.",
        "\n## Voice-invariance geometry",
        "\n![Voice versus actor distances](figures/voice_invariance.png)",
        "\nWithin each event, compare active/passive distance for the same actor with actor-change distance at fixed voice. Euclidean differences are unwhitened and center-invariant; projected scores are not separately normalized for this analysis. Contrast alignment across voices is also exported. Larger voice distance alone cannot establish that actor identity is absent: a smaller direction may be recoverable by a trained classifier. Classifier transfer, not cosine similarity alone, drives the conclusion.",
        "\n## Decision and bounded interpretation",
    ]
    main += ["\n- " + r for r in decision["reasons"]]
    if decision["recommendation"] == "Proceed":
        main += [
            "\nThe primary full and selected-PCA linear probes satisfy the predeclared transfer checks across both voices, held-out topics and joint topic+template evaluation. The earlier opposite-voice prototype/stimulus failure is therefore not sufficient evidence of missing actor-role information. Proceed to a separately designed task-preference pilot, retaining original-sentence provenance and explicit role checks. This does not assert perfect actor understanding in arbitrary natural language. No task pilot was implemented."
        ]
    elif decision["recommendation"] == "Proceed with targeted safeguard":
        main += [
            "\nFull embeddings support the predeclared actor transfer checks, but selected predictive PCA loses reliable accessibility in a protocol with a negative paired event interval. Preserve a separate role-sensitive representation alongside PCA before relying on actor-dependent preference explanations. This is a targeted recommendation, not an implemented repair; do not optimize the old PCA using these labels. No task pilot was implemented."
        ]
    else:
        main += [
            "\nHold actor-dependent preference explanations while resolving the identified transfer limitation. A structured actor–action–recipient channel is a candidate targeted safeguard, not proof that information is absent from the embeddings and not a repair implemented here. If the conclusion is inconclusive, the small diagnostic does not force a representation-defect diagnosis. Validate with independently authored examples rather than repeatedly optimizing this same dataset. No task pilot was implemented."
        ]
    main += [
        "\n## Uncertainty and limitations",
        "\nTwenty manually authored base events are a limited feasibility sample, not80 independent observations or a population benchmark. Uncertainty resamples complete events, keeping their four variants and source-PCA view averaging intact. Fixed-error bootstrap ranges may collapse for all-correct/all-incorrect cases; they cannot reveal unseen errors.99 event-block label permutations repeat the complete training-only alpha selection and supervised fit, with exact label-free operators cached. Tail probabilities have0.01 resolution and are exploratory controls, not a claim of broad confirmatory significance across every related table.",
        "\nThe predeclared primary gate uses MPNet linear probes and requires support in all four specified transfer modes; MiniLM is separately reported, never selected for a better outer result. The gate compares intervals to chance0.5, null p≤0.05, and requires both voice and each tested topic above chance. It does not promote a model by its best single score. Small full/PCA differences with broad paired ranges are not definitive. If progression criteria are unmet without a clear failure, the conclusion remains Inconclusive and actor-dependent claims are held provisionally.",
        "\nThese explicit contrast/negation constructions control entity presence/count and actor/voice factorial structure, but are not all natural grammatical forms. Template-only and joint transfer may be harder than voice transfer within known wording. Both possible actors are named and the recipient is third-party by the event definition. AI semantic review is labelled; no independent human validation is claimed. A paired prototype is not the same task as unpaired classification. The prior recipient-swapping corpus differs in content as well as controls, so improvements do not uniquely assign blame to one old confound.",
        "\n## Provenance and reproduction",
        f"\nPreflight `{file_hash(root(config)/'preflight_seal.json')}` freezes the80 sentences, prior five-case audit, labels, protocols, alpha grid, seed, measurement/dependency code and prior source artifacts before inference. MPNet revision `{source['models']['mpnet']['revision']}` and MiniLM `{source['models']['minilm']['revision']}` reuse original weights, tokenizer, pooling, CPU batching and float32 L2 normalization. Each sentence is embedded alone with an empty prefix; metadata never enters embedding text. Model files and packages are hashed; missing weights fail rather than substitute.",
        "\n[Dataset](../dataset.json) · [Every sentence prediction](../analysis/sentence_predictions.csv) · [Permutation metrics](../analysis/permutation_metrics.csv) · [Voice-invariance rows](../analysis/voice_invariance.csv) · [Selected regularization and null counts](regularization_audit.csv) · [All confusion matrices](confusion_matrices.csv) · [Individual failures](individual_failure_cases.csv). Full fold/scaler/weights/inner-alpha records are in analysis/fits; protocol partitions and selected source K are in analysis/summary.json. Every figure has PNG/SVG/PDF versions. Existing studies and budgets remain unchanged; new API spend$0.",
    ]
    _text_once(folder / "ACTOR_ROLE_VALIDATION_REPORT.md", "\n".join(main) + "\n")
    handoff = [
        "# Actor-role researcher handoff",
        "\nRun from the repository root:",
        "\n```bash",
        "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1",
        ".venv/bin/python -m feature_space_pilot.utility_validation.actor_role --stage all",
        ".venv/bin/python -m feature_space_pilot.utility_validation.actor_role --stage all --recompute",
        ".venv/bin/python -m pytest tests/utility_validation/test_actor_role.py -q",
        ".venv/bin/python -m pytest tests/utility_validation -q",
        ".venv/bin/python -m pytest -q",
        "```",
        "\nStages: audit, embed, analyze, report, verify. Embedding automatically dispatches to the original isolated pinned Sentence Transformers environment. No weights are downloaded, no API credentials read and no paid requests permitted. Statistical code and tests use the project `.venv`. Missing caches are errors; there is no synthetic or alternative model fallback.",
        "\nConfig: configs/actor_role_validation.json. Data: data/utility_validation/actor_role_pairs.csv; prior audit: actor_role_prior_audit.json. Spec: docs/specs/actor_role_validation_prd.md. Persistent scratchpad: docs/notes/scratchpad_actor_role_validation.md. New isolated code: feature_space_pilot/utility_validation/actor_role/. All actual model/config/tokenizer/package and row hashes are in embeddings/*/manifest.json. preflight_seal.json binds data, labels, decision rules, code and original artifacts; review_seal.json binds the reviewed80-sentence table. Source preference/utility targets are never new training targets.",
        "\nTeach-back: independently cross actor identity and grammatical voice within one event, keeping a third-party recipient fixed and both actor names equally present. Compare the old opposite-voice contrast reader with a both-voice prototype and a nested regularized actor classifier. Split by whole event/topic/template as declared; same-event voice transfer is explicitly only a familiarity control. Inner alpha selection sees training topics only. Existing PCA axes are frozen source transformations, not diagnostic fits. Average source-PCA views within each case before resampling base events. Classify actor identity, not value or preference.",
        "\n99 label controls flip all four variants of an event together, repeat every inner selection and supervised fit, and keep the same evaluation scopes. Cached operators are label-free and numerically match actual Ridge classifier refits; a separate known-answer test checks a null column against a fresh run. No actor classifier is a new utility model: its targets are±1 semantic identities. A weak prototype is not evidence of absent embedding information. A failed linear classifier is also not proof of absence.",
        "\nRecompute freshly embeds all160 vectors, reruns all full/PCA readers, regularization/nulls and geometry, and regenerates all reports/plots against immutable existing outputs. Same-device bytes are checked; numeric solver-match tolerance1e-8. Input/code revisions invalidate the seal and require a separately documented run. Report figures use fixed SVG IDs and omit volatile PDF timestamps. Existing source artifacts, Utility Engineering data, frozen embeddings/PCA/results and budget ledgers are verified rather than overwritten. No representation repair or actual task-preference experiment is included.",
    ]
    _text_once(folder / "RESEARCHER_HANDOFF.md", "\n".join(handoff) + "\n")
    freeze(
        path,
        dict(
            preflight_hash=file_hash(root(config) / "preflight_seal.json"),
            analysis_manifest_hash=file_hash(stage / "manifest.json"),
            report_code_hash=file_hash(Path(__file__)),
            analysis_packages={
                p: importlib.metadata.version(p)
                for p in ["numpy", "scipy", "matplotlib", "threadpoolctl"]
            },
            figures=files,
            artifacts={
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file() and p != path
            },
            paid_api_calls=0,
        ),
    )
    verify(config)
    return dict(
        report=str(folder / "ACTOR_ROLE_VALIDATION_REPORT.md"),
        recommendation=decision["recommendation"],
        conclusion=decision["conclusion"],
    )


def verify_report(config):
    verify_analysis(config)
    folder = root(config) / "reports"
    m = read(folder / "manifest.json")
    if m["report_code_hash"] != file_hash(Path(__file__)) or m[
        "analysis_manifest_hash"
    ] != file_hash(root(config) / "analysis/manifest.json"):
        raise ValueError("Actor report code/source identity changed")
    for p, h in m["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Actor report artifact changed: " + p)
    return m
