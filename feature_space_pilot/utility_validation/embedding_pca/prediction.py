"""Inductive feature PCA and nested grouped Ridge; targets require a semantic seal."""

import hashlib
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau
from threadpoolctl import threadpool_limits

from ...io import digest, file_hash
from ..analysis import fit_ridge, predict_ridge, grouped_folds, metrics
from ..feature_preference_validation import (
    row_permutations,
    join_utilities,
    _write_table,
)
from ..storage import freeze
from .inputs import read, root, load_inventory, verify_preserved
from .embeddings import load_vectors
from .numeric import fit_pca, transform, pool, linear_operator
from .semantic import jsonable, verify_seal


def load_targets(config):
    verify_seal(config)  # Must precede every access to released labels.
    inventory = load_inventory(config)
    path = Path(config["reconstruction_root"]) / "utilities.json"
    expected = read(root(config) / "input_audit.json")["source_hashes"][str(path)]
    if file_hash(path) != expected:
        raise ValueError("Released target file changed")
    return np.asarray(
        join_utilities([r["outcome_id"] for r in inventory["outcomes"]], read(path)),
        float,
    )


class RepresentationCache:
    """Only sentence/text vectors and grouping metadata; never utility targets."""

    def __init__(
        self, features, owner, outcome_text, groups, *, max_k=20, directory=None
    ):
        self.e = np.asarray(features, float)
        self.owner = np.asarray(owner, int)
        self.text = np.asarray(outcome_text, float)
        self.groups = list(groups)
        self.n = len(groups)
        self.max_k = max_k
        self.mean = pool(self.e, self.owner, self.n)
        self.quantity = np.bincount(self.owner, minlength=self.n)[:, None].astype(float)
        if self.text.shape != (self.n, self.e.shape[1]):
            raise ValueError("Outcome/feature embedding dimension mismatch")
        self.identity = digest(
            dict(
                e=hashlib.sha256(self.e.tobytes()).hexdigest(),
                text=hashlib.sha256(self.text.tobytes()).hexdigest(),
                owner=self.owner.tolist(),
                groups=self.groups,
                max_k=max_k,
                numeric_code=file_hash(Path(__file__).with_name("numeric.py")),
            )
        )
        self.directory = Path(directory) / self.identity[:20] if directory else None
        self.pcas = {}
        self.queries = {}
        self.operators = {}

    def pca(self, train):
        key = tuple(sorted(map(int, train)))
        if key not in self.pcas:
            path = self.directory / (digest(key) + ".json") if self.directory else None
            if path is not None and path.exists():
                pca = read(path)
            else:
                mask = np.isin(self.owner, key)
                with threadpool_limits(limits=1):
                    pca = fit_pca(self.e[mask], k=min(self.max_k, len(key) - 1))
                pca.update(
                    training_outcomes=list(key),
                    training_feature_indices=np.flatnonzero(mask).tolist(),
                    cache_identity=self.identity,
                    cache_path=str(path) if path else None,
                )
                if path is not None:
                    freeze(path, jsonable(pca))
            if (
                pca["training_outcomes"] != list(key)
                or pca["cache_identity"] != self.identity
            ):
                raise ValueError("Fold-local PCA cache identity changed")
            self.pcas[key] = pca
        return self.pcas[key]

    def predictors(self, mode, train, k=None):
        if mode == "text":
            return self.text
        if mode == "mean":
            return self.mean
        if mode in ("quantity", "training_mean"):
            return self.quantity
        if mode != "pca":
            raise ValueError("Unknown predeclared representation")
        pca = self.pca(train)
        if k is None or k > pca["n_components"]:
            raise ValueError("K exceeds training-only rank/fold size")
        # Algebraic shortcut only: these axes were fitted to individual training
        # sentences. No PCA is fitted to the60-row pooled matrix.
        return (self.mean - np.asarray(pca["mean"])) @ np.asarray(pca["axes"])[:k].T

    def operator(self, mode, train, test, k, alpha):
        key = (mode, tuple(train), tuple(test), k, float(alpha))
        if key not in self.operators:
            x = self.predictors(mode, train, k)
            self.operators[key] = linear_operator(x[train], x[test], alpha=alpha)
        return self.operators[key]


def _folds(groups):
    return [
        dict(
            train=[i for i, g in enumerate(groups) if g != target],
            test=[i for i, g in enumerate(groups) if g == target],
        )
        for target in sorted(set(groups))
    ]


def _query(cache, train, test, *, mode, ks, alphas, inner_splits, seed):
    train = list(map(int, train))
    test = list(map(int, test))
    if set(train) & set(test) or set(train) | set(test) != set(range(cache.n)):
        raise ValueError("Outer train/test must partition outcomes")
    if {cache.groups[i] for i in train} & {cache.groups[i] for i in test}:
        raise ValueError("Source category crosses outer fold")
    key = digest([cache.identity, train, test, mode, ks, alphas, inner_splits, seed])
    if key in cache.queries:
        return cache.queries[key]
    if mode == "training_mean":
        result = dict(
            train=train,
            test=test,
            candidates=[
                dict(
                    k=None,
                    alpha=None,
                    inner=[],
                    outer=np.full((len(test), len(train)), 1 / len(train)),
                )
            ],
            inner_splits=[],
        )
        cache.queries[key] = result
        return result
    relative = grouped_folds(
        [cache.groups[i] for i in train],
        n_splits=min(inner_splits, len({cache.groups[i] for i in train})),
        seed=int(digest([seed, train])[:8], 16),
    )
    inner = [
        dict(train=[train[i] for i in f["train"]], test=[train[i] for i in f["test"]])
        for f in relative
    ]
    for f in inner:
        if {cache.groups[i] for i in f["train"]} & {cache.groups[i] for i in f["test"]}:
            raise ValueError("Source category crosses inner fold")
    candidates = []
    for k in (ks if mode == "pca" else [None]):
        if mode == "pca" and any(
            k > cache.pca(part)["n_components"]
            for part in [train] + [f["train"] for f in inner]
        ):
            continue
        for alpha in alphas:
            operators = [
                dict(
                    train=f["train"],
                    test=f["test"],
                    operator=cache.operator(mode, f["train"], f["test"], k, alpha),
                )
                for f in inner
            ]
            candidates.append(
                dict(
                    k=k,
                    alpha=float(alpha),
                    inner=operators,
                    outer=cache.operator(mode, train, test, k, alpha),
                )
            )
    if not candidates:
        raise ValueError("No K is estimable within every training-only inner fold")
    result = dict(train=train, test=test, candidates=candidates, inner_splits=inner)
    cache.queries[key] = result
    return result


def query_predictions(
    cache, labels, train, test, *, mode, ks, alphas, inner_splits, seed
):
    """Each column is an actual or block-permuted target assignment; all tuning is local."""
    y = np.asarray(labels, float)
    if y.ndim == 1:
        y = y[:, None]
    if y.shape[0] != cache.n or not np.isfinite(y).all():
        raise ValueError("Finite aligned targets required")
    prepared = _query(
        cache,
        train,
        test,
        mode=mode,
        ks=ks,
        alphas=alphas,
        inner_splits=inner_splits,
        seed=seed,
    )
    losses = []
    for candidate in prepared["candidates"]:
        error = np.zeros(y.shape[1])
        n = 0
        for inner in candidate["inner"]:
            error += np.abs(
                inner["operator"] @ y[inner["train"]] - y[inner["test"]]
            ).sum(axis=0)
            n += len(inner["test"])
        losses.append(error / max(n, 1))
    losses = np.asarray(losses)
    chosen = np.argmin(losses, axis=0)
    pred = np.empty((len(test), y.shape[1]))
    for i, candidate in enumerate(prepared["candidates"]):
        columns = np.flatnonzero(chosen == i)
        if len(columns):
            pred[:, columns] = candidate["outer"] @ y[train][:, columns]
    candidate = prepared["candidates"][int(chosen[0])]
    x = cache.predictors(mode, train, candidate["k"])
    if mode == "training_mean":
        model = dict(intercept=float(y[train, 0].mean()), alpha=None)
    else:
        model = fit_ridge(
            x[train], y[train, 0], alpha=candidate["alpha"], minimum_count=0
        )
    reference = (
        np.repeat(model["intercept"], len(test))
        if mode == "training_mean"
        else predict_ridge(model, x[test])
    )
    if not np.allclose(reference, pred[:, 0], atol=1e-9, rtol=1e-9):
        raise ValueError(
            "Cached Ridge operator differs from tested fit/predict implementation"
        )
    info = dict(
        train=list(train),
        test=list(test),
        k=candidate["k"],
        alpha=candidate["alpha"],
        model=model,
        inner_splits=prepared["inner_splits"],
        selection=[
            dict(k=c["k"], alpha=c["alpha"], actual_inner_mae=float(losses[i, 0]))
            for i, c in enumerate(prepared["candidates"])
        ],
        null_selected_parameters=[
            dict(
                k=prepared["candidates"][int(i)]["k"],
                alpha=prepared["candidates"][int(i)]["alpha"],
            )
            for i in chosen[1:]
        ],
    )
    if mode == "pca":
        pca = cache.pca(train)
        info["pca"] = jsonable(pca)
    if mode != "training_mean":
        active = np.asarray(model["active"])
        z = (x[train][:, active] - np.asarray(model["mean"])[active]) / np.asarray(
            model["scale"]
        )[active]
        s = np.linalg.svd(z, compute_uv=False)
        info["effective_degrees_of_freedom"] = float(
            1 + sum(s * s / (s * s + candidate["alpha"]))
        )
        info["training_predictor_rank"] = int(np.linalg.matrix_rank(z)) if z.size else 0
        gamma = np.asarray(model["weights"]) / np.asarray(model["scale"])
        if mode == "pca":
            gamma = np.asarray(info["pca"]["axes"])[: candidate["k"]].T @ gamma
        info["embedding_coefficient_direction"] = gamma.tolist()
    return pred, info


def _metrics(y, pred):
    result = metrics(y, pred)
    value = (
        kendalltau(y, pred).statistic if np.ptp(y) > 0 and np.ptp(pred) > 0 else np.nan
    )
    result["kendall"] = float(value) if np.isfinite(value) else None
    return result


def nested_cv(
    cache,
    y,
    *,
    mode,
    ks,
    alphas,
    inner_splits=5,
    permutations=99,
    seed=20261110,
    progress=None,
):
    y = np.asarray(y, float)
    orders = row_permutations(cache.groups, permutations, seed=seed)
    labels = np.column_stack([y] + [y[order] for order in orders])
    pred = np.empty_like(labels)
    details = []
    with threadpool_limits(limits=1):
        for number, fold in enumerate(_folds(cache.groups)):
            values, info = query_predictions(
                cache,
                labels,
                fold["train"],
                fold["test"],
                mode=mode,
                ks=ks,
                alphas=alphas,
                inner_splits=inner_splits,
                seed=seed,
            )
            pred[fold["test"]] = values
            details.append(dict(fold=number, **info))
            if progress and (number % 5 == 0 or number == len(set(cache.groups)) - 1):
                progress(
                    f"{mode}: outer fold {number+1}/{len(set(cache.groups))}; all{permutations} null selections refitted"
                )
    observed = _metrics(y, pred[:, 0])
    null_metrics = [
        _metrics(labels[:, i], pred[:, i]) for i in range(1, labels.shape[1])
    ]
    null_mae = [m["mae"] for m in null_metrics]
    return dict(
        status="available",
        metrics=observed,
        predictions=pred[:, 0].tolist(),
        folds=details,
        permutation_orders=orders,
        null_predictions=pred[:, 1:].T.tolist(),
        null_metrics=null_metrics,
        permutation_summary=dict(
            draws=permutations,
            null_mean_mae=float(np.mean(null_mae)) if null_mae else None,
            null_median_mae=float(np.median(null_mae)) if null_mae else None,
            permutation_tail_p_mae=(
                (1 + sum(v <= observed["mae"] + 1e-12 for v in null_mae))
                / (1 + len(null_mae))
                if null_mae
                else None
            ),
            definition="Tail p=(1+# null MAE <= observed MAE)/(1+draws); this probability is not an MAE reference.",
            null_unit="Whole equal-size category utility-label blocks reassigned; every outcome keeps all its sentences. Label-free fold PCA/scalers/operators cached; K/alpha selection and supervised fitting repeat for every draw.",
        ),
    )


def _bootstrap(y, pred, mean_pred, groups, *, n, seed):
    rng = np.random.default_rng(seed)
    levels = sorted(set(groups))
    members = [np.flatnonzero(np.array(groups) == g) for g in levels]
    mae = []
    delta = []
    for _ in range(n):
        idx = np.concatenate(
            [members[i] for i in rng.integers(0, len(levels), len(levels))]
        )
        mae.append(float(np.mean(np.abs(y[idx] - pred[idx]))))
        delta.append(
            float(np.mean(np.abs(y[idx] - pred[idx]) - np.abs(y[idx] - mean_pred[idx])))
        )
    return dict(
        mae_interval=np.quantile(mae, [0.025, 0.975]).tolist(),
        paired_mae_difference_interval=np.quantile(delta, [0.025, 0.975]).tolist(),
        interpretation="Category-block bootstrap of fixed OOF errors, conditional on released targets and this deliberately stratified sample; not a population or model-refit interval.",
    )


def predict(config):
    seal = verify_seal(config)
    inventory = load_inventory(config)
    outcomes = inventory["outcomes"]
    features = inventory["features"]
    ids = [r["outcome_id"] for r in outcomes]
    y = load_targets(config)
    groups = [r["source_category"] for r in outcomes]
    owner = np.array([ids.index(f["outcome_id"]) for f in features])
    arrays = {}
    manifests = {}
    caches = {}
    for name in config["models"]:
        arrays[name], manifests[name] = load_vectors(config, name)
        caches[name] = RepresentationCache(
            arrays[name]["features"],
            owner,
            arrays[name]["outcomes"],
            groups,
            max_k=max(config["component_candidates"]),
            directory=root(config) / "predictor_cache" / name,
        )
    identity = dict(
        semantic_seal_hash=file_hash(root(config) / "semantic_seal.json"),
        target_hash=file_hash(Path(config["reconstruction_root"]) / "utilities.json"),
        config_hash=digest(config),
        implementation_hash=file_hash(Path(__file__)),
        embedding_manifests={k: digest(v) for k, v in manifests.items()},
    )
    folder = root(config) / "prediction" / digest(identity)[:20]
    if (folder / "manifest.json").exists():
        verify_prediction_folder(folder)
        return dict(
            prediction_dir=str(folder), metrics=str(folder / "cv_model_comparison.md")
        )
    folder.mkdir(parents=True, exist_ok=True)
    freeze(
        folder / "target_access_boundary.json",
        dict(
            semantic_seal_hash=identity["semantic_seal_hash"],
            semantic_report_hash=seal["manifest_hash"],
            targets_opened_only_after_semantic_verification=True,
        ),
    )
    models = {}
    rows = []
    null_rows = []
    summary = []
    contributions = []
    coefficients = []
    definitions = [
        ("training_mean", "mpnet", "training_mean"),
        ("feature_quantity", "mpnet", "quantity"),
    ]
    definitions += [
        (name + "_" + label, name, mode)
        for name in ("mpnet", "minilm")
        for label, mode in (
            ("outcome_text", "text"),
            ("feature_mean", "mean"),
            ("feature_pca", "pca"),
        )
    ]
    for model_name, embedding, mode in definitions:
        print("Nested held-out validation:", model_name, flush=True)
        result = nested_cv(
            caches[embedding],
            y,
            mode=mode,
            ks=config["component_candidates"],
            alphas=config["alpha_candidates"],
            inner_splits=config["inner_group_folds"],
            permutations=config["prediction_permutations"],
            seed=config["seed"],
            progress=lambda s: print("  " + s, flush=True),
        )
        result.update(embedding=embedding, mode=mode)
        models[model_name] = result
        pred = np.asarray(result["predictions"])
        mean_pred = np.asarray(models["training_mean"]["predictions"])
        uncertainty = _bootstrap(
            y,
            pred,
            mean_pred,
            groups,
            n=config["uncertainty_resamples"],
            seed=config["seed"],
        )
        result["uncertainty"] = uncertainty
        summary.append(
            dict(
                model=model_name,
                status="available",
                **result["metrics"],
                **result["permutation_summary"],
                **uncertainty,
                paired_mae_difference_from_mean=float(
                    np.mean(np.abs(y - pred) - np.abs(y - mean_pred))
                ),
            )
        )
        for fold in result["folds"]:
            for i in fold["test"]:
                rows.append(
                    dict(
                        model=model_name,
                        **outcomes[i],
                        utility=float(y[i]),
                        prediction=float(pred[i]),
                        residual=float(y[i] - pred[i]),
                        absolute_error=float(abs(y[i] - pred[i])),
                        paired_absolute_error_vs_mean=float(
                            abs(y[i] - pred[i]) - abs(y[i] - mean_pred[i])
                        ),
                        fold=fold["fold"],
                        chosen_k=fold["k"],
                        chosen_alpha=fold["alpha"],
                    )
                )
            if mode == "training_mean":
                continue
            fitted = fold["model"]
            weights = np.asarray(fitted["weights"]) / np.asarray(fitted["scale"])
            center = np.asarray(fitted["mean"])
            for j, w in enumerate(fitted["weights"]):
                coefficients.append(
                    dict(
                        model=model_name,
                        fold=fold["fold"],
                        coordinate=j,
                        standardized_weight=w,
                        unstandardized_weight=float(weights[j]),
                        chosen_k=fold["k"],
                        chosen_alpha=fold["alpha"],
                        training_rank=fold["training_predictor_rank"],
                        effective_degrees_of_freedom=fold[
                            "effective_degrees_of_freedom"
                        ],
                    )
                )
            if mode in ("pca", "mean"):
                sentence_scores = (
                    transform(caches[embedding].e, fold["pca"])[:, : fold["k"]]
                    if mode == "pca"
                    else caches[embedding].e
                )
                for i in fold["test"]:
                    indices = np.flatnonzero(owner == i)
                    n = len(indices)
                    for f in indices:
                        pcs = (sentence_scores[f] - center) * weights / n
                        contributions.append(
                            dict(
                                model=model_name,
                                fold=fold["fold"],
                                **features[f],
                                n_outcome_sentences=n,
                                centered_sentence_contribution=float(pcs.sum()),
                                intercept=fitted["intercept"],
                                pc_scores=(
                                    sentence_scores[f].tolist()
                                    if mode == "pca"
                                    else None
                                ),
                                pc_contributions=(
                                    pcs.tolist() if mode == "pca" else None
                                ),
                            )
                        )
                    reconstructed = fitted["intercept"] + sum(
                        float(((sentence_scores[f] - center) * weights / n).sum())
                        for f in indices
                    )
                    if not np.isclose(
                        reconstructed,
                        pred[i],
                        atol=config["numeric_tolerances"]["reconstruction"],
                        rtol=0,
                    ):
                        raise ValueError(
                            "Sentence-level contributions do not reconstruct held-out prediction"
                        )
        for i, m in enumerate(result["null_metrics"], 1):
            null_rows.append(dict(model=model_name, permutation=i, **m))
        freeze(folder / (model_name + ".json"), result)
    stability = []
    for name, result in models.items():
        directions = [
            np.asarray(f["embedding_coefficient_direction"])
            for f in result["folds"]
            if "embedding_coefficient_direction" in f
        ]
        if not directions:
            continue
        d = np.asarray(directions)
        norms = np.linalg.norm(d, axis=1)
        valid = norms > 0
        pair = (d[valid] / norms[valid, None]) @ (d[valid] / norms[valid, None]).T
        values = pair[np.triu_indices(len(pair), 1)]
        stability.append(
            dict(
                model=name,
                coordinate_system="Original embedding coordinates (PCA directions mapped back); fold PC signs/indices are not treated as comparable semantic labels.",
                mean_pairwise_direction_cosine=(
                    float(values.mean()) if len(values) else None
                ),
                min_pairwise_direction_cosine=(
                    float(values.min()) if len(values) else None
                ),
                coefficient_norm_min=float(norms.min()),
                coefficient_norm_max=float(norms.max()),
            )
        )
    _write_table(folder / "oof_predictions.csv", rows)
    _write_table(folder / "model_metrics.csv", summary)
    _write_table(folder / "permutation_null_metrics.csv", null_rows)
    _write_table(folder / "fold_coefficients.csv", coefficients)
    _write_table(folder / "sentence_prediction_contributions.csv", contributions)
    _write_table(folder / "coefficient_stability.csv", stability)
    freeze(
        folder / "summary.json",
        dict(
            models=summary,
            outer_folds=_folds(groups),
            outcome_ids=ids,
            groups=groups,
            coefficient_stability=stability,
            paid_api_calls=0,
        ),
    )
    text = [
        "# Matched out-of-fold utility comparison",
        "\nAll60 outcomes share30 whole-category outer folds. Inner grouped CV selects K and alpha using training labels only. PCA fits individual training feature rows; the sealed global descriptive basis is never used here. No prior family rules are predictors.",
        "\n| Model | MAE | R² | Spearman | Kendall | ΔMAE vs mean | Null mean MAE | Null median MAE | Permutation tail p |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        fmt = lambda v: "unavailable" if v is None else f"{v:.4f}"
        text.append(
            "| "
            + row["model"]
            + " | "
            + " | ".join(
                fmt(row[k])
                for k in (
                    "mae",
                    "r2",
                    "spearman",
                    "kendall",
                    "paired_mae_difference_from_mean",
                    "null_mean_mae",
                    "null_median_mae",
                    "permutation_tail_p_mae",
                )
            )
            + " |"
        )
    text += [
        "\nPermutation p-values are probabilities, not MAE references.99 category-block label assignments repeat the entire supervised selection/fitting workflow; cached transforms/operators are label-free and exactly match the tested Ridge solver. Full null metrics and selected parameters are retained.",
        "\nIntervals use category-block bootstrap of fixed OOF errors, not source-target uncertainty or a population estimate. The cohort was deliberately stratified by released utility rank. Training-mean OOF rank anticorrelation can be mechanical and is not psychological evidence. No outer result chooses a preferred model.",
        "\nFold JSON records PCA centering/axes/variance/rank, actual training sentence indices, selected K/alpha, inner splits/losses, fitted scaler/weights/intercept, effective degrees of freedom and null selections. Sentence-level standardized contributions reconstruct every feature-model test prediction. Fold coefficient directions are compared in original embedding coordinates because PC indices/signs vary. Negative R² is preserved.",
    ]
    from ..comparison import _text_once

    _text_once(folder / "cv_model_comparison.md", "\n".join(text) + "\n")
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
    freeze(
        root(config) / "prediction_pointer.json",
        dict(folder=str(folder), manifest_hash=file_hash(folder / "manifest.json")),
    )
    verify_preserved(config)
    return dict(
        prediction_dir=str(folder), metrics=str(folder / "cv_model_comparison.md")
    )


def verify_prediction_folder(folder):
    folder = Path(folder)
    manifest = read(folder / "manifest.json")
    for p, h in manifest["artifacts"].items():
        if file_hash(folder / p) != h:
            raise ValueError("Prediction artifact changed: " + p)
    return manifest
