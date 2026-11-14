"""Label-free feature PCA and exact training-only Ridge prediction operators."""

import numpy as np
from scipy.linalg import eigh

from ..analysis import fit_ridge


def fit_pca(embeddings, *, k=20, weights=None):
    e = np.asarray(embeddings, float)
    if e.ndim != 2 or len(e) < 2 or not np.isfinite(e).all():
        raise ValueError("Finite individual-sentence embedding rows required")
    if weights is None:
        w = np.full(len(e), 1 / len(e))
    else:
        w = np.asarray(weights, float)
        if w.shape != (len(e),) or not np.isfinite(w).all() or np.any(w <= 0):
            raise ValueError("Positive sentence fitting weights required")
        w = w / w.sum()
    mean = w @ e
    centered = e - mean
    cov = (centered * w[:, None]).T @ centered / (1 - w @ w)
    eigenvalues, axes = eigh(cov, check_finite=False, driver="evd")
    eigenvalues = np.maximum(eigenvalues[::-1], 0)
    axes = axes[:, ::-1].T
    threshold = (
        max(e.shape) * np.finfo(float).eps * (eigenvalues[0] if len(eigenvalues) else 0)
    )
    rank = int(sum(eigenvalues > threshold))
    count = min(int(k), rank)
    axes = axes[:count].copy()
    for row in axes:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    variance = eigenvalues.sum()
    ratios = eigenvalues / variance if variance else eigenvalues
    positive = ratios[ratios > 0]
    return dict(
        mean=mean,
        axes=axes,
        explained_variance=eigenvalues[:count],
        explained_variance_ratio=ratios[:count],
        all_eigenvalues=eigenvalues,
        numerical_rank=rank,
        effective_spectral_rank=(
            float(np.exp(-sum(positive * np.log(positive)))) if len(positive) else 0
        ),
        n_feature_rows=len(e),
        n_components=count,
        whiten=False,
        coordinate_standardization=False,
        weighted=weights is not None,
    )


def transform(e, pca):
    return (np.asarray(e, float) - pca["mean"]) @ np.asarray(pca["axes"]).T


def pool(scores, owner, n_outcomes):
    x = np.asarray(scores, float)
    owner = np.asarray(owner, int)
    if (
        x.ndim != 2
        or len(owner) != len(x)
        or np.any(owner < 0)
        or np.any(owner >= n_outcomes)
    ):
        raise ValueError("Sentence/outcome alignment error")
    counts = np.bincount(owner, minlength=n_outcomes)
    if np.any(counts == 0):
        raise ValueError("Missing outcome sentences cannot become zero predictors")
    total = np.zeros((n_outcomes, x.shape[1]))
    np.add.at(total, owner, x)
    return total / counts[:, None]


def linear_operator(train, test, *, alpha):
    x = np.asarray(train, float)
    q = np.asarray(test, float)
    fitted = fit_ridge(x, np.zeros(len(x)), alpha=alpha, minimum_count=0)
    active = np.asarray(fitted["active"])
    mean = np.asarray(fitted["mean"])
    scale = np.asarray(fitted["scale"])
    z = (x[:, active] - mean[active]) / scale[active]
    zt = (q[:, active] - mean[active]) / scale[active]
    cross = zt @ z.T
    raw = np.linalg.solve(z @ z.T + alpha * np.eye(len(x)), cross.T).T
    return raw - raw.mean(axis=1, keepdims=True) + 1 / len(x)
