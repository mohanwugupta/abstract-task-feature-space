"""Research synthesis and standalone figures from verified, completed stages."""

from collections import Counter
import csv
import importlib.metadata
import re
from pathlib import Path
import subprocess

import numpy as np

from ...io import digest, file_hash, write_json
from ..comparison import _text_once
from ..storage import freeze
from .inputs import load_inventory, read, root, verify_preserved
from .prediction import load_targets, verify_prediction_folder
from .preferences import verify_preference_folder
from .semantic import verify_seal


def paired_comparison(y, prediction, reference, groups, *, resamples, seed):
    if prediction is None or reference is None:
        return dict(status="unavailable", mae_difference=None, interval=None)
    errors = np.abs(np.asarray(y) - prediction) - np.abs(np.asarray(y) - reference)
    levels = sorted(set(groups))
    members = [np.flatnonzero(np.asarray(groups) == g) for g in levels]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(resamples):
        idx = np.concatenate(
            [members[i] for i in rng.integers(0, len(levels), len(levels))]
        )
        draws.append(float(errors[idx].mean()))
    return dict(
        status="available",
        mae_difference=float(errors.mean()),
        interval=np.quantile(draws, [0.025, 0.975]).tolist(),
        definition="First minus reference absolute error; negative favors first. Category bootstrap of fixed OOF errors, conditional on this stratified cohort and released point targets; no model refitting.",
    )


def _csv(path):
    with Path(path).open(newline="") as handle:
        return list(csv.DictReader(handle))


def _figures(folder, semantic, models, y, preferences):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {"font.size": 10, "svg.hashsalt": "feature_embedding_pca_v1", "figure.dpi": 120}
    )
    saved = []

    def save(fig, name):
        fig.tight_layout()
        for ext in ("png", "svg", "pdf"):
            path = folder / (name + "." + ext)
            metadata = (
                {"CreationDate": None, "ModDate": None}
                if ext == "pdf"
                else {"Date": None} if ext == "svg" else None
            )
            fig.savefig(path, bbox_inches="tight", metadata=metadata)
            saved.append(path.name)
        plt.close(fig)

    names = list(models)
    values = [models[n]["metrics"]["mae"] for n in names]
    intervals = np.array([models[n]["uncertainty"]["mae_interval"] for n in names])
    fig, ax = plt.subplots(figsize=(10, 5))
    positions = np.arange(len(names))
    ax.barh(
        positions, values, color=["#8799a5"] * 2 + ["#277e91"] * 3 + ["#b06c45"] * 3
    )
    ax.errorbar(
        values,
        positions,
        xerr=np.maximum(
            0, np.vstack([values - intervals[:, 0], intervals[:, 1] - values])
        ),
        fmt="none",
        ecolor="#152a36",
        capsize=3,
    )
    ax.set_yticks(positions, labels=names)
    ax.invert_yaxis()
    ax.set_xlabel("Category-held-out MAE (lower is better)")
    ax.set_title(
        "Same 60 outcomes and 30 outer folds; fixed-OOF category bootstrap intervals"
    )
    save(fig, "utility_mae")
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    limits = [
        min(y.min(), min(min(models[n]["predictions"]) for n in names)),
        max(y.max(), max(max(models[n]["predictions"]) for n in names)),
    ]
    for ax, name in zip(
        axes, ["mpnet_outcome_text", "mpnet_feature_mean", "mpnet_feature_pca"]
    ):
        ax.scatter(y, models[name]["predictions"], c="#277e91", s=24, alpha=0.8)
        ax.plot(limits, limits, "--", color="#8799a5")
        ax.set_title(
            name.replace("mpnet_", "").replace("_", " ")
            + f"\nMAE {models[name]['metrics']['mae']:.3f}; R² {models[name]['metrics']['r2']:.3f}"
        )
        ax.set_xlabel("Released GPT-4o utility")
    axes[0].set_ylabel("Held-out prediction")
    save(fig, "mpnet_oof_predictions")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for model, color in [("mpnet", "#277e91"), ("minilm", "#b06c45")]:
        pca = read(semantic / model / "full_data_pca.json")
        ratios = np.asarray(pca["explained_variance_ratio"])
        axes[0].plot(np.arange(1, 21), ratios * 100, "o-", label=model, color=color)
        axes[1].plot(
            np.arange(1, 21), ratios.cumsum() * 100, "o-", label=model, color=color
        )
    for ax in axes:
        ax.set_xlabel("Descriptive PC")
        ax.set_xticks([1, 5, 10, 15, 20])
        ax.legend()
    axes[0].set_ylabel("Explained variance (%)")
    axes[1].set_ylabel("Cumulative variance (%)")
    fig.suptitle("Utility-free individual-sentence PCA; not the predictive basis")
    save(fig, "descriptive_variance")
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True)
    for ax, model in zip(axes, ["mpnet", "minilm"]):
        stability = read(semantic / model / "stability.json")
        matrix = np.asarray(
            [r["matched_absolute_cosines"] for r in stability["category_delete"]]
        )
        image = ax.imshow(matrix.T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        ax.set_ylabel(model + " PC")
        ax.set_yticks([0, 4, 9, 14, 19], labels=[1, 5, 10, 15, 20])
        fig.colorbar(image, ax=ax, label="Matched |loading cosine|")
    axes[-1].set_xlabel("Deleted source category (alphabetical; 30 separate fits)")
    fig.suptitle("Individual axes can exchange or rotate; see exported subspace angles")
    save(fig, "category_delete_stability")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, model in zip(axes, ["mpnet", "minilm"]):
        rows = _csv(semantic / model / "minimal_pair_audit.csv")
        dims = list(dict.fromkeys(r["dimension"] for r in rows))
        pos = np.arange(len(dims))
        for offset, kind, color in [
            (-0.18, "opposite", "#b06c45"),
            (0.18, "paraphrase", "#277e91"),
        ]:
            vals = [
                float(
                    next(
                        r["cosine"]
                        for r in rows
                        if r["dimension"] == d and r["comparison"] == kind
                    )
                )
                for d in dims
            ]
            ax.bar(pos + offset, vals, width=0.36, color=color, label=kind)
        ax.set_xticks(pos, labels=dims, rotation=55, ha="right")
        ax.set_ylim(0, 1)
        ax.set_title(model)
        ax.legend()
    axes[0].set_ylabel("Cosine with diagnostic anchor (higher means closer)")
    save(fig, "polarity_minimal_pairs")
    fig, ax = plt.subplots(figsize=(10, 5))
    primary = [r for r in preferences["models"] if r["model"] in names]
    positions = np.arange(len(primary))
    a = [r["oof_observed_graph"]["common_denominator_accuracy"] for r in primary]
    b = [
        r["joint_endpoint_source_holdout"]["common_denominator_accuracy"]
        for r in primary
    ]
    ax.barh(
        positions - 0.17,
        a,
        height=0.34,
        color="#277e91",
        label="OOF observed graph (119 resolved edges)",
    )
    ax.barh(
        positions + 0.17,
        b,
        height=0.34,
        color="#b06c45",
        label="Joint-category source holdout (12 resolved edges)",
    )
    ax.set_yticks(positions, labels=[r["model"] for r in primary])
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.axvline(0.5, color="#8799a5", ls="--")
    ax.set_xlabel("Directional agreement; predicted ties receive 0.5 credit")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=9)
    save(fig, "observed_preference_agreement")
    return saved


def _prose(text):
    # Repair prose spacing inherited from the archived stage tables while leaving
    # model names, revision hashes, paths and scientific values unchanged.
    words = "All|all|same|with|and|of|the|first|across|both|before|completed|existing|these|only|previous|earlier|original|for|at|in|about|including|into|no|each|any|by|was|is|without|than|over|on|every|Only|The|data"
    return re.sub(r"\b(" + words + r")(?=\d)", r"\1 ", text)


def point_report(config, pointer):
    """Advance only the presentation index; archive every prior pointer unchanged."""
    path = root(config) / "final_report_pointer.json"
    history = root(config) / "report_pointer_history"
    if path.exists():
        old = read(path)
        freeze(history / (digest(old) + ".json"), old)
        if old == pointer:
            return
    freeze(history / (digest(pointer) + ".json"), pointer)
    write_json(path, pointer)


def report(config):
    seal = verify_seal(config)
    preservation = verify_preserved(config)
    inventory = load_inventory(config)
    semantic = Path(seal["folder"])
    pp = read(root(config) / "prediction_pointer.json")
    ep = read(root(config) / "preference_pointer.json")
    prediction = Path(pp["folder"])
    preference = Path(ep["folder"])
    for pointer, folder in [(pp, prediction), (ep, preference)]:
        if file_hash(folder / "manifest.json") != pointer["manifest_hash"]:
            raise ValueError("Completed stage manifest changed")
    verify_prediction_folder(prediction)
    verify_preference_folder(preference)
    code = {str(p): file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    identity = dict(
        semantic_manifest_hash=seal["manifest_hash"],
        prediction_manifest_hash=pp["manifest_hash"],
        preference_manifest_hash=ep["manifest_hash"],
        code_hashes=code,
        config_hash=digest(config),
    )
    folder = root(config) / "reports" / digest(identity)[:20]
    if (folder / "manifest.json").exists():
        verify_report_folder(folder)
        return dict(
            report=str(folder / "EMBEDDING_PCA_VALIDATION_REPORT.md"),
            figures=str(folder / "figures"),
        )
    folder.mkdir(parents=True, exist_ok=True)
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    models = {
        r["model"]: read(prediction / (r["model"] + ".json"))
        for r in read(prediction / "summary.json")["models"]
    }
    pref = read(preference / "summary.json")
    y = load_targets(config)
    groups = [o["source_category"] for o in inventory["outcomes"]]
    comparisons = {}
    for embedding in ["mpnet", "minilm"]:
        for mode in ["feature_mean", "feature_pca"]:
            name = embedding + "_" + mode
            ref = embedding + "_outcome_text"
            comparisons[name + "_vs_text"] = paired_comparison(
                y,
                np.asarray(models[name]["predictions"]),
                np.asarray(models[ref]["predictions"]),
                groups,
                resamples=config["uncertainty_resamples"],
                seed=config["seed"],
            )
        comparisons[embedding + "_pca_vs_mean"] = paired_comparison(
            y,
            np.asarray(models[embedding + "_feature_pca"]["predictions"]),
            np.asarray(models[embedding + "_feature_mean"]["predictions"]),
            groups,
            resamples=config["uncertainty_resamples"],
            seed=config["seed"],
        )
    freeze(folder / "paired_comparisons.json", comparisons)
    figure_files = _figures(figures, semantic, models, y, pref)
    semantic_summary = read(semantic / "summary.json")
    summary = read(prediction / "summary.json")
    primary = models["mpnet_feature_pca"]
    text = models["mpnet_outcome_text"]
    mean = models["training_mean"]
    contrast = comparisons["mpnet_feature_pca_vs_text"]
    fmt = lambda x: "unavailable" if x is None else f"{x:.4f}"
    relative = lambda path: Path(__import__("os").path.relpath(path, folder)).as_posix()
    lines = [
        "# Semantic-feature embeddings, PCA and utility validation",
        f"\nCompleted offline on the fixed60-outcome feasibility cohort:120 existing generations and944 verbatim feature sentences. MPNet feature-level PCA → outcome pooling → nested Ridge achieved held-out MAE **{primary['metrics']['mae']:.4f}**, R² **{primary['metrics']['r2']:.4f}**; original-outcome MPNet text achieved MAE {text['metrics']['mae']:.4f}, and the training mean {mean['metrics']['mae']:.4f}. This is evidence of predictive information in the elicited representation under the frozen protocol, not evidence that GPT-4o internally uses these components.",
        f"\n[Start with the sealed sentence explorer]({relative(semantic/'PC_INTERPRETATION_REPORT.html')}). It exposes all20 PCs, both15-sentence poles, near-zero examples, exact native provenance, category diagnostics, outcome contributions, searchable/downloadable scores, nearest neighbors and polarity controls. [MiniLM explorer]({relative(semantic/'minilm/PC_INTERPRETATION_REPORT.html')}).",
        "\n## Preserved inputs and method",
        "\nThe cohort has30 source categories with two outcomes each, deliberately selected using category and released GPT-4o utility rank. It is a fixed target-stratified feasibility sample, not an IID population sample. Each native sentence occurrence remains one PCA observation; outcomes with more propositions receive more fitting weight. Outcome pools average their own sentences across both repetitions. Native repeated text is retained; exporter duplicate jobs are rejected. No23-family labels or rules enter any predictor.",
        "\nMPNet embeds each feature sentence alone into768 dimensions; MiniLM independently embeds it into384. Separate vectors represent the60 original outcome descriptions. All are finite L2-normalized float32 vectors, with exact row IDs, model/tokenizer/pooling/weight hashes and environment versions. No feature input was truncated. PCA centers individual sentence embeddings without coordinate z-scoring or whitening.",
        "\nGlobal20-PC PCA is only a descriptive/transductive map. Every predictive outer and inner fit recomputes its PCA from the feature rows belonging to training outcomes only. It then averages projected sentences within each outcome. For a fixed basis, averaging and projection commute; fitting PCA to the60 averaged rows would be a different method and is not done.",
        "\nAll eight models use the same30 whole-category held-out folds. Training-only five-group inner CV selects K∈{2,5,10,20} and alpha∈{0.1,1,10,100} jointly. Predictors/scalers/constant filtering/Ridge are fitted within the relevant training fold. The existing tested Ridge implementation is reused. Every actual test prediction matches the cached exact linear prediction operator and every feature-model sentence decomposition reconstructs the outcome prediction within1e-8. All fold means, axes, variance, rank, inner splits/losses, scalers, coefficients, intercepts and selected parameters are retained.",
        "\n## Semantic audit, frozen before utility fitting",
        "\nTwenty MPNet interpretation hypotheses were reviewed by this coding agent against all30 extreme sentences and eight diverse near-zero examples per PC; they are explicitly exploratory AI interpretations. No independent human review is complete. MiniLM axes remain unlabelled. PC1 contrasts environmental/material consequences with human–AI relationships; PC3 mixes felt experience and closeness against governance/financial obligations, including nausea on the experiential pole. Later axes often resist a single coherent label. These labels were not revised using utility results.",
        "\n**Boundary deviation:** an incidental truncated preview of the raw preference file occurred after all20 hypothesis statements were written but before semantic sealing completed. No hypotheses, axes, features or embedding settings changed afterward, and no released utility values were read before the seal. Semantic computation itself accepts no targets or preferences. The sealed report is utility-blind computationally; a fully preference-blind manual-review claim is not warranted. Independent human validation remains pending.",
        f"\nThe semantic manifest `{seal['manifest_hash']}` and interpretation digest `{seal['review_hash']}` were verified before the utility loader ran. The target access receipt references that seal. The preview deviation above is preserved in the handoff and scratchpad rather than silently treating the manual workflow as perfectly blind.",
        "\n![Descriptive explained variance](figures/descriptive_variance.png)",
        "\n| Model | First20-PC variance | Category-delete max subspace angle range | Balanced-fit mean matched cosine |",
        "|---|---:|---:|---:|",
    ]
    for name, s in semantic_summary.items():
        angles = s["max_subspace_angles"]
        balanced = s["balanced_match"]["matched_absolute_cosines"]
        lines.append(
            f"| {name} | {s['cumulative20']:.2%} | {min(angles):.1f}°–{max(angles):.1f}° | {np.mean(balanced):.4f} |"
        )
    lines += [
        "\nCategory association is assessed at the60-outcome level with adjusted eta-squared and499 category-label permutations preserving group sizes; it does not treat944 sentences as independent outcomes. With only two outcomes/category, raw eta-squared is strongly biased upward. Many PCs reflect source topic, and these descriptive tests do not establish psychological dimensions. All30 category-delete fits use optimal absolute-loading assignment/sign alignment only for diagnostic comparison. Small adjacent eigenvalue gaps allow axes to swap/rotate; substantial maximum subspace angles also preclude calling the entire20-dimensional basis invariant. Equal-total-weight-per-outcome PCA is a separate sensitivity, retaining the unweighted primary fit.",
        "\n![Category-delete loading stability](figures/category_delete_stability.png)",
        "\n![Minimal-pair polarity audit](figures/polarity_minimal_pairs.png)",
        "\nOpposite causal-direction and beneficiary sentences are closer than paraphrase controls in both models. MPNet does this for2/8 diagnostic triplets; MiniLM for5/8. For example, MPNet causal reversal cosine is0.9116 versus0.8950 for its paraphrase, and beneficiary reversal0.9173 versus0.8392. This is a frozen small diagnostic set, not a validation population. Topical closeness fails to guarantee preserved evaluative direction; no utility-based remapping or embedding tuning was performed.",
        "\n## Matched utility prediction",
        "\n![Held-out MAE](figures/utility_mae.png)",
        "\n" + (prediction / "cv_model_comparison.md").read_text().split("\n", 1)[1],
        "\n![MPNet predictions](figures/mpnet_oof_predictions.png)",
        "\n| Paired contrast (first minus reference MAE) | ΔMAE |95% category-bootstrap interval |",
        "|---|---:|---|",
    ]
    for name, row in comparisons.items():
        lines.append(
            f"| {name} | {row['mae_difference']:.4f} | [{row['interval'][0]:.4f}, {row['interval'][1]:.4f}] |"
        )
    lines += [
        f"\nMPNet PCA versus direct text changes MAE by {contrast['mae_difference']:.4f}, with fixed-OOF category-bootstrap interval [{contrast['interval'][0]:.4f}, {contrast['interval'][1]:.4f}]. These are paired errors on the same60 outcomes, conditional on released point utilities and this sample. MiniLM feature pooling improves on its direct-text baseline, but PCA does not improve on its feature mean. The primary model was specified in advance; we do not select a preferred embedding model from outer-fold scores.",
        "\nThe99 null draws exchange utility-label blocks between equal-size categories, leaving each outcome’s complete feature bundle intact. Each draw repeats supervised inner selection and fitting. Label-independent fold PCA/scalers and exact Ridge operators are cached; a synthetic known-answer test checks equivalence to separately rerunning nested CV on permuted labels. Null mean/median MAE are loss references; tail p is a separate probability. A reported p=0.01 is the resolution floor of99 draws, not a precise tail estimate. These eight correlated model comparisons are descriptive and are not multiplicity-adjusted confirmatory tests.",
        "\nTraining-mean OOF rank anticorrelation is mechanical under held-out target construction and should not be interpreted as a preference. Negative R² values are preserved. Full-dimensional models have far more coordinates than outcomes; Ridge regularization and held-out controls limit overfitting but do not make coefficients causal. Coefficient directions are compared after mapping fold-local PCs back to original embedding coordinates, rather than assigning the same meaning to PC indices across folds.",
        "\n| Model | Chosen K counts across30 outer folds | Alpha counts | Mean coefficient-direction cosine |",
        "|---|---|---|---:|",
    ]
    stability = {r["model"]: r for r in summary["coefficient_stability"]}
    for name, model in models.items():
        ks = dict(Counter(str(f["k"]) for f in model["folds"]))
        alphas = dict(Counter(str(f["alpha"]) for f in model["folds"]))
        lines.append(
            f"| {name} | {ks} | {alphas} | {fmt(stability.get(name,{}).get('mean_pairwise_direction_cosine'))} |"
        )
    lines += [
        "\n## Observed preferences and triads",
        "\n![Observed preference agreement](figures/observed_preference_agreement.png)",
        "\n"
        + (preference / "preference_reconstruction.md").read_text().split("\n", 1)[1],
        "\nThe utility MAE improvement does not translate into strong observed edge reconstruction: MPNet PCA agrees with67/119 resolved graph edges (56.3%) and7/12 jointly excluded source-holdout edges (58.3%), reconstructing all three directions in2/28 resolved complete triads. Its feature-mean comparator has8/12 joint-holdout agreement. Tiny edge counts and overlapping globally estimated targets prevent strong preference generalization claims. No observed edge is imputed.",
        "\n## Decision and limits",
        "\nContinue with one frozen, independently evaluated representation protocol rather than further prompt optimization: this cohort supports additional utility signal beyond MPNet original-outcome text, while polarity, axis interpretation and observed-edge reconstruction remain weak. Validate the predeclared MPNet Option A on an independently specified cohort before making a broad claim about feature elicitation. Do not use the observed best outer score to redesign the method and call the same60 outcomes independent validation. No further collection or paid execution was performed here.",
        "\nThe earlier23-family failure remains historical context, not a new input or a directly matched estimate of this representation’s improvement. External embeddings, PCA and Ridge are measurement/prediction tools; they do not identify GPT-4o’s internal utility mechanism. Generated characteristic propositions can include assumptions; embedding them preserves their text rather than establishing their factual validity. Independent semantic review and new-cohort validation remain substantive follow-ups.",
        "\n## Outputs and reproducibility",
        f"\n[Native inventory]({relative(root(config)/'feature_inventory.json')}); [input/source/ledger hashes]({relative(root(config)/'input_audit.json')}); [MPNet embedding manifest]({relative(root(config)/'feature_embeddings/mpnet/manifest.json')}); [MiniLM manifest]({relative(root(config)/'feature_embeddings/minilm/manifest.json')}); [full sentence scores]({relative(semantic/'pc_feature_scores.csv')}); [outcome scores]({relative(semantic/'pc_outcome_scores.csv')}); [semantic audit]({relative(semantic/'semantic_audit.md')}); [human worksheet]({relative(semantic/'mpnet/human_review_worksheet.md')}).",
        f"\n[All480 OOF rows]({relative(prediction/'oof_predictions.csv')}); [sentence prediction contributions]({relative(prediction/'sentence_prediction_contributions.csv')}); [792 null loss rows]({relative(prediction/'permutation_null_metrics.csv')}); [fold coefficients]({relative(prediction/'fold_coefficients.csv')}); [observed edge CSV]({relative(preference/'observed_edge_predictions.csv')}); [joint-holdout CSV]({relative(preference/'source_holdout_joint_predictions.csv')}); [observed triad CSV]({relative(preference/'observed_triad_reconstruction.csv')}). All plots have standalone PNG, SVG and PDF versions.",
        f"\nSource preservation verified: {preservation['source_files']} hashed inputs and {preservation['ledgers']} pre-existing budget ledgers unchanged. All old artifacts are read-only inputs. New paid API calls: **0**; cost **$0**. Public weights and packages were fetched once; subsequent stages and replay use only workspace caches. [Agent handoff](AGENT_HANDOFF.md) records commands, hashes, environment and teach-back.",
    ]
    _text_once(
        folder / "EMBEDDING_PCA_VALIDATION_REPORT.md", _prose("\n".join(lines)) + "\n"
    )
    versions = {
        p: importlib.metadata.version(p)
        for p in ["numpy", "scipy", "scikit-learn", "matplotlib", "threadpoolctl"]
    }
    git_head = subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    freeze(
        folder / "provenance.json",
        dict(
            identity=identity,
            git_head=git_head,
            working_tree="Uncommitted user and task changes present; exact module hashes above are authoritative.",
            analysis_packages=versions,
            config=config,
            preservation=preservation,
            semantic_seal=seal,
            figure_files=figure_files,
            paired_comparisons=comparisons,
            manual_boundary_deviation="Raw preference preview after all hypotheses written but before seal completed; no changes afterward; utility values unopened until verified seal.",
            paid_api_calls=0,
            paid_cost_usd=0,
        ),
    )
    commands = "\n".join(
        ".venv/bin/python -m feature_space_pilot.utility_validation.embedding_pca --stage "
        + stage
        + (" --seal" if stage == "interpret" else "")
        for stage in ["audit", "embed", "interpret", "predict", "preferences", "report"]
    )
    handoff = f"""# Reproducible agent handoff

Run from the repository root. Use the project environment for all statistical code and tests. The embed CLI automatically uses the isolated, pinned inference environment in `artifacts/utility_embedding_pca/python_deps/inference_env`.

```bash
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
{commands}
.venv/bin/python -m pytest tests/utility_validation -q
.venv/bin/python -m pytest -q
```

The model cache is selected by exact model ID/revision in `configs/utility_feature_embedding_pca.json`. MPNet revision e8c3b32edf5434bc2275fc9bab85f82640a19130; MiniLM revision1110a243fdf4706b3f48f1d95db1a4f5529b4d41. All selected model/tokenizer/pooling files are hashed in their embedding manifests. Full inference package lock: `artifacts/utility_embedding_pca/inference_requirements.lock.txt`. The original environment had incompatible Hub/Transformers and broken torchvision; an isolated task-local environment resolves this without modifying project packages.

First installation needs public pretrained weights and Python packages; inference and all analysis are local CPU. No API credentials or budget writes are used. Weight retrieval failure raises an error; there is no synthetic or alternative-model fallback. Download helper: `model_files(config, name, allow_download=True)`; only needed when creating a new absent cache. Reruns verify immutable manifests and return existing outputs; altered config/input/semantic-review hashes are rejected. Embedding norm tolerance1e-5, sentence/prediction reconstruction1e-8, numerical replay tolerance1e-7. Same-device deterministic settings and full environment hashes are recorded. Device/library changes require a new, separately documented run.

Teach-back: each of944 native sentences contributes a normalized embedding row. Feature-level PCA finds directions of variation among these rows. A60-outcome representation averages each outcome's own projected sentences. Averaging/projection commute for a fixed basis; fitting PCA after averaging would change the basis. The global semantic map is descriptive only. Every held-out category and each inner validation group receives axes fitted exclusively to its corresponding training sentences. Ridge and inner K/alpha selection use only training utilities.99 category-block permutations repeat all supervised tuning/fitting, caching only label-free transforms and exact linear operators. Per-sentence standardized contributions plus the training intercept sum to the held-out predicted utility.

Interpretation requires inspecting both exact sentence poles and near-zero counterexamples. AI hypotheses are frozen, exploratory and not independently validated; PC signs are arbitrary and neighboring axes can rotate. Equal-outcome-weight PCA, category-deletion matching and subspace angles are sensitivities, never utility-guided rotations. A raw-preference preview occurred after writing all hypotheses but before the seal completed; the manual review is not claimed fully preference-blind. No hypotheses changed and utilities were unopened until seal verification.

Use observed source edges only. A source-holdout edge-specific fit excludes the full categories of both endpoints from PCA, scaling, utility fitting and inner tuning. Observed and predicted ties are separate. Missing edges remain missing. Scalar transitivity is mathematical construction, not empirical validation. Released point utilities were globally estimated from overlapping preference records.

Read `provenance.json` for code/config/source/semantic/model hashes, `paired_comparisons.json` for paired intervals, stage manifests for output hashes, fold JSON for fitted arrays/indices, and the persistent root scratchpad for RED→GREEN history and final validation. Git base: {git_head}. Exact current module hashes are in this folder's provenance; unrelated earlier changes are preserved.
"""
    _text_once(folder / "AGENT_HANDOFF.md", handoff)
    freeze(
        folder / "manifest.json",
        dict(
            identity=identity,
            artifacts={
                str(p.relative_to(folder)): file_hash(p)
                for p in sorted(folder.rglob("*"))
                if p.is_file()
            },
        ),
    )
    point_report(
        config,
        dict(folder=str(folder), manifest_hash=file_hash(folder / "manifest.json")),
    )
    verify_preserved(config)
    return dict(
        report=str(folder / "EMBEDDING_PCA_VALIDATION_REPORT.md"), figures=str(figures)
    )


def verify_report_folder(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for p, h in manifest["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Research report changed: " + p)
    return manifest
