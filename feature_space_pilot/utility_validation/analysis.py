"""Small, explicit NumPy/SciPy analyses with training-only nested Ridge fits."""

from collections import defaultdict
import math

import numpy as np
from scipy.stats import spearmanr

from ..io import digest

ALPHAS = (0.1, 1.0, 10.0, 100.0)


def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or np.ptp(a) == 0 or np.ptp(b) == 0:
        return None
    r = float(spearmanr(a, b).statistic)
    return r if math.isfinite(r) else None


def benjamini_hochberg(values):
    p = np.asarray(values, float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 1.0
    for pos in range(len(p) - 1, -1, -1):
        index = order[pos]
        running = min(running, p[index] * len(p) / (pos + 1))
        adjusted[index] = running
    return adjusted.tolist()


def grouped_folds(groups, *, n_splits=5, seed=20261109):
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    if len(members) < n_splits or n_splits < 2:
        raise ValueError(
            "Insufficient independent template groups for grouped cross-validation"
        )
    order = sorted(members, key=lambda g: (-len(members[g]), digest([seed, g])))
    bins = [[] for _ in range(n_splits)]
    for group in order:
        target = min(range(n_splits), key=lambda k: (len(bins[k]), k))
        bins[target].extend(members[group])
    all_indices = set(range(len(groups)))
    return [
        dict(train=sorted(all_indices - set(test)), test=sorted(test)) for test in bins
    ]


def _matrix(x):
    x = np.asarray(x, float)
    if x.ndim != 2 or not np.all(np.isfinite(x)):
        raise ValueError(
            "Expected a finite 2D representation; missing rows must be reported and dropped"
        )
    return x


def fit_ridge(x, y, *, alpha, minimum_count=0):
    x = _matrix(x)
    y = np.asarray(y, float)
    if len(x) != len(y) or not np.all(np.isfinite(y)) or alpha <= 0:
        raise ValueError("Invalid Ridge training data or regularization")
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    active = scale > 1e-12
    if minimum_count:
        counts = (x != 0).sum(axis=0)
        active &= (counts >= minimum_count) & (counts <= len(x) - minimum_count)
    z = (x[:, active] - mean[active]) / scale[active]
    centered = y - y.mean()
    weights = np.zeros(x.shape[1])
    if z.shape[1]:
        # Dual form avoids a large embedding-dimension square solve.
        weights[active] = z.T @ np.linalg.solve(
            z @ z.T + alpha * np.eye(len(z)), centered
        )
    return dict(
        mean=mean.tolist(),
        scale=np.where(active, scale, 1.0).tolist(),
        active=active.tolist(),
        weights=weights.tolist(),
        intercept=float(y.mean()),
        alpha=float(alpha),
        minimum_count=minimum_count,
    )


def predict_ridge(model, x):
    x = _matrix(x)
    z = (x - np.array(model["mean"])) / np.array(model["scale"])
    return model["intercept"] + z @ np.array(model["weights"])


def metrics(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    denom = float(np.sum((y - y.mean()) ** 2))
    return dict(
        spearman=spearman(y, p),
        mae=float(np.mean(np.abs(y - p))),
        r2=float(1 - np.sum((y - p) ** 2) / denom) if denom > 0 else None,
    )


def cross_validate(x, y, groups, folds, *, mean_baseline=False, minimum_count=3):
    x = _matrix(x)
    y = np.asarray(y, float)
    if len(x) != len(y) or len(groups) != len(y) or not np.all(np.isfinite(y)):
        raise ValueError("Outcome alignment or utility availability error")
    if sorted(i for f in folds for i in f["test"]) != list(range(len(y))):
        raise ValueError("Frozen test folds must partition the outcomes exactly once")
    predictions = np.zeros(len(y))
    details = []
    for fi, fold in enumerate(folds):
        train = np.array(fold["train"], int)
        test = np.array(fold["test"], int)
        if set(train) & set(test) or set(train) | set(test) != set(range(len(y))):
            raise ValueError("Invalid train/test partition")
        if {groups[i] for i in train} & {groups[i] for i in test}:
            raise ValueError("Template group leaks across train/test")
        if mean_baseline:
            model = dict(intercept=float(y[train].mean()))
            pred = np.repeat(model["intercept"], len(test))
            tuning = []
        else:
            train_groups = [groups[i] for i in train]
            inner = grouped_folds(
                train_groups, n_splits=min(5, len(set(train_groups))), seed=fi
            )
            tuning = []
            for alpha in ALPHAS:
                losses = []
                for split in inner:
                    itrain = train[split["train"]]
                    ival = train[split["test"]]
                    fitted = fit_ridge(
                        x[itrain], y[itrain], alpha=alpha, minimum_count=minimum_count
                    )
                    losses.append(
                        float(np.mean(np.abs(y[ival] - predict_ridge(fitted, x[ival]))))
                    )
                tuning.append(dict(alpha=alpha, inner_mae=float(np.mean(losses))))
            alpha = min(tuning, key=lambda t: (t["inner_mae"], t["alpha"]))["alpha"]
            model = fit_ridge(
                x[train], y[train], alpha=alpha, minimum_count=minimum_count
            )
            pred = predict_ridge(model, x[test])
        predictions[test] = pred
        details.append(
            dict(
                fold=fi,
                train=fold["train"],
                test=fold["test"],
                model=model,
                tuning=tuning,
                metrics=metrics(y[test], pred),
            )
        )
    variability = {}
    for key in ("spearman", "mae", "r2"):
        values = [f["metrics"][key] for f in details if f["metrics"][key] is not None]
        variability[key] = dict(
            mean=float(np.mean(values)) if values else None,
            sd=float(np.std(values, ddof=1)) if len(values) > 1 else None,
            n_folds=len(values),
        )
    return dict(
        metrics=metrics(y, predictions),
        predictions=predictions.tolist(),
        folds=details,
        fold_variability=variability,
    )


def _members(groups):
    members = defaultdict(list)
    for i, g in enumerate(groups):
        members[g].append(i)
    return [np.array(members[g], int) for g in sorted(members)]


def _bootstrap_indices(groups, rng):
    blocks = _members(groups)
    return np.concatenate(
        [blocks[i] for i in rng.integers(0, len(blocks), size=len(blocks))]
    )


def _permute_blocks(y, groups, rng):
    blocks = _members(groups)
    strata = defaultdict(list)
    for block in blocks:
        strata[len(block)].append(block)
    out = y.copy()
    exchangeable = False
    for same_size in strata.values():
        if len(same_size) > 1:
            exchangeable = True
        for target, source in zip(same_size, rng.permutation(len(same_size))):
            out[target] = y[same_size[source]]
    return out, exchangeable


def associations(
    x, y, groups, family_ids, *, resamples=499, seed=20261109, minimum_count=3
):
    x = _matrix(x)
    y = np.asarray(y, float)
    rng = np.random.default_rng(seed)
    results = []
    for j, fid in enumerate(family_ids):
        column = x[:, j]
        count = int(np.count_nonzero(column))
        if (
            count < minimum_count
            or count > len(x) - minimum_count
            or np.ptp(column) == 0
        ):
            continue
        r = spearman(column, y)
        if r is None:
            continue
        boots = []
        null = []
        exchangeable = False
        for _ in range(resamples):
            idx = _bootstrap_indices(groups, rng)
            value = spearman(column[idx], y[idx])
            if value is not None:
                boots.append(value)
            permuted, exchangeable = _permute_blocks(y, groups, rng)
            value = spearman(column, permuted)
            if value is not None:
                null.append(value)
        ci = np.quantile(boots, [0.025, 0.975]).tolist() if boots else None
        p = (
            (1 + sum(abs(t) >= abs(r) for t in null)) / (1 + len(null))
            if null and exchangeable
            else None
        )
        results.append(
            dict(
                family_id=fid,
                n_elicited=count,
                spearman=r,
                ci_95=ci,
                p_value=p,
                p_method="two-sided equal-size template-block permutation",
                uncertainty="template-group bootstrap; conditional on released utility estimates",
                exploratory=True,
            )
        )
    tested = [r for r in results if r["p_value"] is not None]
    for row, q in zip(tested, benjamini_hochberg([r["p_value"] for r in tested])):
        row["q_value"] = q
    for row in results:
        row.setdefault("q_value", None)
    return results


def compare_to_mean(y, pred, mean_pred, groups, *, resamples=499, seed=20261109):
    y, pred, mean_pred = map(lambda a: np.asarray(a, float), (y, pred, mean_pred))
    delta = np.abs(y - pred) - np.abs(y - mean_pred)
    rng = np.random.default_rng(seed)
    samples = [
        float(delta[_bootstrap_indices(groups, rng)].mean()) for _ in range(resamples)
    ]
    return dict(
        mae_difference=float(delta.mean()),
        ci_95=np.quantile(samples, [0.025, 0.975]).tolist(),
        interpretation="Negative difference favors representation over mean baseline; grouped paired bootstrap of fixed OOF predictions",
    )


def pca(x, family_ids, *, minimum_count=3):
    x = _matrix(x)
    count = (x != 0).sum(axis=0)
    active = (
        (x.std(axis=0) > 1e-12)
        & (count >= minimum_count)
        & (count <= len(x) - minimum_count)
    )
    if sum(active) < 2 or len(x) < 3:
        return dict(
            status="unavailable",
            reason="Fewer than two sufficiently represented nonconstant features",
        )
    z = (x[:, active] - x[:, active].mean(axis=0)) / x[:, active].std(axis=0)
    u, s, vt = np.linalg.svd(z, full_matrices=False)
    if s[1] < 1e-10:
        return dict(status="unavailable", reason="Feature matrix has rank below two")
    # Freeze a sign convention without utility labels.
    for j in range(2):
        if vt[j, np.argmax(np.abs(vt[j]))] < 0:
            vt[j] *= -1
            u[:, j] *= -1
    labels = np.array(family_ids)[active]
    loadings = [
        {str(label): float(value) for label, value in zip(labels, component)}
        for component in vt[:2]
    ]
    return dict(
        status="available",
        scores=(u[:, :2] * s[:2]).tolist(),
        explained_variance=(s[:2] ** 2 / np.sum(s**2)).tolist(),
        loadings=loadings,
        retained_families=labels.tolist(),
        excluded_families=np.array(family_ids)[~active].tolist(),
        scope="Exploratory standardized PCA fitted on all represented outcomes without utility labels",
        limitation="Small-sample component stability is unverified; rare columns excluded; components not optimized for utility",
    )
