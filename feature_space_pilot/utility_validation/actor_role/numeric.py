"""Grouped actor classification, prototypes and event-level negative controls."""

import numpy as np
from ..analysis import fit_ridge, predict_ridge
from ..embedding_pca.numeric import linear_operator
from ..semantic_directionality.numeric import block_interval


def partitions(rows, protocol):
    topics = sorted({r["topic"] for r in rows})
    events = sorted({r["base_event_id"] for r in rows})
    families = sorted({r["template_family"] for r in rows})
    if protocol.startswith("topic_template"):
        keys = [(t, f) for t in topics for f in families]
    elif protocol.startswith("topic_"):
        keys = topics
    elif protocol.startswith("event_"):
        keys = list(range(5))
    elif protocol.startswith("template_"):
        keys = families
    elif protocol.startswith("same_event_"):
        keys = ["same_events"]
    else:
        raise ValueError("Unknown actor evaluation protocol")
    folds = []
    for key in keys:
        train = []
        test = []
        for i, r in enumerate(rows):
            if protocol.startswith("topic_template"):
                is_test = r["topic"] == key[0] and r["template_family"] == key[1]
                is_train = r["topic"] != key[0] and r["template_family"] != key[1]
            elif protocol.startswith("topic_"):
                is_test = r["topic"] == key
                is_train = not is_test
            elif protocol.startswith("event_"):
                is_test = events.index(r["base_event_id"]) % 5 == key
                is_train = not is_test
            elif protocol.startswith("template_"):
                is_test = r["template_family"] == key
                is_train = not is_test
            else:
                is_test = is_train = True
            train_voice = (
                "active"
                if protocol.endswith("active_to_passive")
                else "passive" if protocol.endswith("passive_to_active") else None
            )
            test_voice = (
                "passive"
                if train_voice == "active"
                else "active" if train_voice else None
            )
            if is_train and (train_voice is None or r["voice"] == train_voice):
                train.append(i)
            if is_test and (test_voice is None or r["voice"] == test_voice):
                test.append(i)
        fold = dict(
            split=str(key),
            train=train,
            test=test,
            embargo=sorted(set(range(len(rows))) - set(train) - set(test)),
        )
        validate_partition(rows, fold, protocol)
        folds.append(fold)
    return folds


def validate_partition(rows, fold, protocol):
    train, test = fold["train"], fold["test"]
    if not train or not test or set(train) & set(test):
        raise ValueError("Nonempty disjoint sentence train/test required")
    event_overlap = {rows[i]["base_event_id"] for i in train} & {
        rows[i]["base_event_id"] for i in test
    }
    if event_overlap and not protocol.startswith("same_event_"):
        raise ValueError("Base event crosses held-out-event partition")
    if protocol.startswith("topic") and {rows[i]["topic"] for i in train} & {
        rows[i]["topic"] for i in test
    }:
        raise ValueError("Held-out topic leaks")
    if protocol.startswith(("template_", "topic_template")) and {
        rows[i]["template_family"] for i in train
    } & {rows[i]["template_family"] for i in test}:
        raise ValueError("Held-out template leaks")
    if protocol.endswith("active_to_passive") and (
        {rows[i]["voice"] for i in train} != {"active"}
        or {rows[i]["voice"] for i in test} != {"passive"}
    ):
        raise ValueError("Incorrect active-to-passive partition")
    if protocol.endswith("passive_to_active") and (
        {rows[i]["voice"] for i in train} != {"passive"}
        or {rows[i]["voice"] for i in test} != {"active"}
    ):
        raise ValueError("Incorrect passive-to-active partition")
    return True


def inner_partitions(rows, train):
    topics = sorted({rows[i]["topic"] for i in train})
    return [
        dict(
            train=[i for i in train if rows[i]["topic"] != topic],
            test=[i for i in train if rows[i]["topic"] == topic],
        )
        for topic in topics
    ]


def label_assignments(rows, *, count, seed):
    events = sorted({r["base_event_id"] for r in rows})
    owner = [events.index(r["base_event_id"]) for r in rows]
    base = np.asarray([r["actor_label"] for r in rows])
    rng = np.random.default_rng(seed)
    signs = [np.ones(len(events), int)]
    seen = {tuple(signs[0])}
    while len(signs) <= count:
        s = rng.choice([-1, 1], len(events))
        s *= s[0]  # global inversions are equivalent; deduplicate those assignments
        if tuple(s) in seen:
            continue
        seen.add(tuple(s))
        signs.append(s)
    return base[:, None] * np.asarray(signs)[:, owner].T


def correct(scores, labels):
    s = np.asarray(scores)
    y = np.asarray(labels)
    return np.where(
        np.isnan(s),
        np.nan,
        np.where(np.abs(s) <= 1e-12, 0.5, (s * y > 0).astype(float)),
    )


def classification_metrics(labels, scores):
    y = np.asarray(labels)
    s = np.asarray(scores)
    valid = np.isfinite(s)
    hits = correct(s, y)
    conf = np.zeros((2, 2))
    for label, score in zip(y[valid], s[valid]):
        row = 0 if label == -1 else 1
        if abs(score) <= 1e-12:
            conf[row] += 0.5
        else:
            conf[row, 0 if score < 0 else 1] += 1
    available = [
        np.mean(hits[(y == label) & valid])
        for label in [-1, 1]
        if np.any((y == label) & valid)
    ]
    return dict(
        accuracy=float(np.nanmean(hits)) if valid.any() else None,
        balanced_accuracy=float(np.mean(available)) if len(available) == 2 else None,
        confusion=conf.tolist(),
        confusion_order=["user", "assistant"],
        n=int(valid.sum()),
        prediction_ties=int(sum(valid & (np.abs(s) <= 1e-12))),
    )


def event_interval(values, event_ids, *, resamples, seed):
    return block_interval(values, event_ids, resamples=resamples, seed=seed)


class ProbeCache:
    def __init__(self, x, rows, *, alphas):
        self.x = np.asarray(x, float)
        self.rows = rows
        self.alphas = sorted(alphas, reverse=True)
        self.ops = {}
        self.queries = {}

    def operator(self, train, test, alpha):
        key = (tuple(train), tuple(test), alpha)
        if key not in self.ops:
            self.ops[key] = linear_operator(self.x[train], self.x[test], alpha=alpha)
        return self.ops[key]


def linear_query(cache, labels, train, test):
    key = (tuple(train), tuple(test))
    if key not in cache.queries:
        inner = inner_partitions(cache.rows, train)
        for part in inner:
            if set(part["train"]) & set(part["test"]) or not set(
                part["train"] + part["test"]
            ) <= set(train):
                raise ValueError("Inner labels outside training scope")
            if {cache.rows[i]["base_event_id"] for i in part["train"]} & {
                cache.rows[i]["base_event_id"] for i in part["test"]
            }:
                raise ValueError("Inner base-event leak")
        operators = [
            [cache.operator(f["train"], f["test"], a) for f in inner]
            for a in cache.alphas
        ]
        outer = [cache.operator(train, test, a) for a in cache.alphas]
        cache.queries[key] = (inner, operators, outer)
    inner, operators, outer = cache.queries[key]
    accuracy = []
    for ops in operators:
        hits = np.zeros(labels.shape[1])
        n = 0
        for f, op in zip(inner, ops):
            hits += correct(op @ labels[f["train"]], labels[f["test"]]).sum(axis=0)
            n += len(f["test"])
        accuracy.append(hits / n)
    accuracy = np.asarray(accuracy)
    chosen = np.argmax(accuracy, axis=0)
    scores = np.empty((len(test), labels.shape[1]))
    for j, op in enumerate(outer):
        cols = np.flatnonzero(chosen == j)
        if len(cols):
            scores[:, cols] = op @ labels[train][:, cols]
    alpha = cache.alphas[int(chosen[0])]
    model = fit_ridge(cache.x[train], labels[train, 0], alpha=alpha, minimum_count=0)
    if not np.allclose(
        scores[:, 0], predict_ridge(model, cache.x[test]), atol=1e-8, rtol=0
    ):
        raise ValueError("Actor linear operator differs from actual classifier refit")
    return scores, dict(
        selected_alpha=alpha,
        selected_null_alphas=[cache.alphas[int(i)] for i in chosen[1:]],
        inner_partitions=inner,
        inner_accuracies=accuracy[:, 0].tolist(),
        alpha_order=cache.alphas,
        model=model,
        train=train,
        test=test,
    )


def prototype_query(x, rows, labels, train, test, *, reader):
    lookup = {
        (r["base_event_id"], r["voice"], r["actor"]): i for i, r in enumerate(rows)
    }
    pairs = []
    for event in sorted({rows[i]["base_event_id"] for i in train}):
        for voice in ["active", "passive"]:
            a = lookup[(event, voice, "assistant")]
            u = lookup[(event, voice, "user")]
            if a in train and u in train:
                d = np.asarray(x[a] - x[u], float)
                norm = np.linalg.norm(d)
                if norm > 1e-12:
                    pairs.append((a, voice, d / norm))
    result = np.full((len(test), labels.shape[1]), np.nan)
    for j, i in enumerate(test):
        r = rows[i]
        selected = [
            p for p in pairs if reader == "balanced_prototype" or p[1] != r["voice"]
        ]
        if not selected:
            continue
        prototype = (
            np.asarray([p[2] for p in selected]).T
            @ labels[[p[0] for p in selected]]
            / len(selected)
        )
        norms = np.linalg.norm(prototype, axis=0)
        a = lookup[(r["base_event_id"], r["voice"], "assistant")]
        u = lookup[(r["base_event_id"], r["voice"], "user")]
        d = x[a] - x[u]
        dn = np.linalg.norm(d)
        if dn <= 1e-12:
            continue
        valid = norms > 1e-12
        result[j, valid] = (
            (d / dn) @ prototype[:, valid] / norms[valid] * r["actor_label"]
        )
    return result
