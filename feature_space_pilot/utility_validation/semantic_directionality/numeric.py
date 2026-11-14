"""Target-free relationship diagnostics and frozen linear-model algebra."""

from itertools import product
import numpy as np
from ..analysis import predict_ridge
from ..embedding_pca.numeric import transform


def triplet_metrics(a, b, paraphrase):
    a, b, p = map(lambda x: np.asarray(x, float), [a, b, paraphrase])
    cos = lambda x: float(a @ x / (np.linalg.norm(a) * np.linalg.norm(x)))
    sp, sr = cos(p), cos(b)
    return dict(
        paraphrase_cosine=sp,
        reversal_cosine=sr,
        similarity_margin=sp - sr,
        paraphrase_closer=float(0.5 if abs(sp - sr) < 1e-12 else sp > sr),
        difference_norm=float(np.linalg.norm(a - b)),
    )


def retention(delta, axes):
    d = np.asarray(delta, float)
    a = np.asarray(axes, float)
    denom = float(d @ d)
    if denom <= 1e-24:
        return None
    value = float(np.linalg.norm(a @ d) ** 2 / denom)
    if value < -1e-10 or value > 1 + 1e-8:
        raise ValueError("PCA retention outside orthogonal-projection range")
    return float(np.clip(value, 0, 1))


def topic_sign_orders(rows):
    topics = sorted({r["topic"] for r in rows})
    owner = [topics.index(r["topic"]) for r in rows]
    return np.asarray(list(product([-1, 1], repeat=len(topics))), float)[:, owner]


def alignment_probe(differences, rows):
    d = np.asarray(differences, float)
    oriented = np.zeros_like(d)
    valid = np.zeros(len(rows), bool)
    for i, r in enumerate(rows):
        norm = np.linalg.norm(d[i])
        if (
            r.get("relation_orientation") in [-1, 1]
            and norm > 1e-12
            and np.isfinite(norm)
        ):
            oriented[i] = d[i] * r["relation_orientation"] / norm
            valid[i] = True
    result = []
    for i, r in enumerate(rows):
        train = [
            j
            for j, s in enumerate(rows)
            if valid[j]
            and s["stratum"] == r["stratum"]
            and s["topic"] != r["topic"]
            and s["template_family"] != r["template_family"]
        ]
        prototype = oriented[train].mean(axis=0) if train else np.zeros(d.shape[1])
        norm = np.linalg.norm(prototype)
        score = (
            float(oriented[i] @ prototype / norm) if valid[i] and norm > 1e-12 else None
        )
        correct = (
            (0.5 if abs(score) < 1e-12 else float(score > 0))
            if score is not None
            else None
        )
        result.append(
            dict(
                pair_id=r["pair_id"],
                topic=r["topic"],
                template_family=r["template_family"],
                stratum=r["stratum"],
                training_indices=train,
                training_pair_ids=[rows[j]["pair_id"] for j in train],
                alignment=score,
                balanced_correct=correct,
                n_training_pairs=len(train),
                evaluation="Both ordered contrasts; classes balanced, ties half credit. Held-out topic and template family absent from prototype.",
            )
        )
    return result


def block_interval(values, groups, *, resamples, seed):
    valid = [i for i, v in enumerate(values) if v is not None and np.isfinite(v)]
    if not valid:
        return None
    x = np.asarray([values[i] for i in valid])
    g = [groups[i] for i in valid]
    levels = sorted(set(g))
    sums = np.array([x[np.array(g) == t].sum() for t in levels])
    counts = np.array([sum(a == t for a in g) for t in levels])
    rng = np.random.default_rng(seed)
    draw = rng.integers(0, len(levels), (resamples, len(levels)))
    means = sums[draw].sum(axis=1) / counts[draw].sum(axis=1)
    return np.quantile(means, [0.025, 0.975]).tolist()


def replacement_pool(features, index, replacement):
    x = np.asarray(features, float)
    b = np.asarray(replacement, float)
    if x.ndim != 2 or not 0 <= index < len(x) or b.shape != (x.shape[1],):
        raise ValueError("One aligned replacement required")
    changed = x.copy()
    changed[index] = b
    return x.mean(axis=0), changed.mean(axis=0)


def score_change(original, modified, pca, model, *, k):
    a = transform(np.asarray(original)[None, :], pca)[0, :k]
    b = transform(np.asarray(modified)[None, :], pca)[0, :k]
    scores = predict_ridge(model, np.vstack([a, b]))
    contribution = (b - a) / np.asarray(model["scale"]) * np.asarray(model["weights"])
    if not np.isclose(sum(contribution), scores[1] - scores[0], atol=1e-9, rtol=0):
        raise ValueError(
            "Frozen standardized contributions fail to reconstruct score difference"
        )
    return dict(
        original_prediction=float(scores[0]),
        modified_prediction=float(scores[1]),
        prediction_change=float(scores[1] - scores[0]),
        original_pc_scores=a.tolist(),
        modified_pc_scores=b.tolist(),
        pooled_pc_difference=(b - a).tolist(),
        pc_prediction_contributions=contribution.tolist(),
    )


def gate_decision(strata, sensitivity_interval):
    reasons = []
    for name, s in strata.items():
        full, selected, change = (
            s["full_interval"],
            s["selected_interval"],
            s["change_interval"],
        )
        if full and full[1] < 0.5:
            reasons.append(
                name
                + ": full-space accessibility interval below chance (not proof of absent information)"
            )
        if (
            full
            and selected
            and change
            and full[0] > 0.5
            and change[1] < 0
            and selected[1] <= 0.5
        ):
            reasons.append(
                name + ": supported full-space relation lost after selected PCA"
            )
    if sensitivity_interval and sensitivity_interval[1] < 0.5:
        reasons.append("Warranted frozen-model substitution agreement below chance")
    if reasons:
        return dict(recommendation="Hold and repair", reasons=reasons)
    supported = all(
        s["full_interval"]
        and s["selected_interval"]
        and s["full_interval"][0] > 0.5
        and s["selected_interval"][0] > 0.5
        for s in strata.values()
    )
    if supported and sensitivity_interval and sensitivity_interval[0] > 0.5:
        return dict(
            recommendation="Proceed",
            reasons=[
                "Every primary relation stratum and warranted substitution interval supported above chance"
            ],
        )
    return dict(
        recommendation="Proceed with safeguards",
        reasons=[
            "Some operations remain ambiguous or underpowered; do not declare missing information or make unsupported task-property claims"
        ],
    )
