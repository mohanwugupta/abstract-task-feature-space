import copy
import json
from pathlib import Path

import numpy as np
import pytest

from feature_space_pilot.utility_validation.embedding_pca.inputs import (
    inventory_from_records,
)
from feature_space_pilot.utility_validation.embedding_pca.numeric import (
    fit_pca,
    transform,
    pool,
    linear_operator,
)


def test_native_inventory_preserves_repetitions_and_rejects_duplicate_jobs():
    outcomes = [
        dict(
            outcome_id="x",
            outcome_text="Original text.",
            source_category="c",
            source_outcome_id="9",
        )
    ]
    records = [
        dict(
            job_id="j" + str(rep),
            outcome_id="x",
            repetition=rep,
            features=["  A feature.  "],
            usage=dict(response_id="r" + str(rep)),
        )
        for rep in (1, 2)
    ]
    original = copy.deepcopy(records)
    result = inventory_from_records(records, outcomes, expected=(1, 2, 2))
    assert (
        len(result["features"]) == 2
        and result["features"][0]["proposition"] == "  A feature.  "
    )
    assert result["features"][0]["source_response_id"] == "r1"
    assert result["features"][0]["source_outcome_id"] == "9"
    assert result["features"][0]["row_id"] != result["features"][1]["row_id"]
    assert records == original
    with pytest.raises(ValueError, match="duplicate|Duplicate"):
        inventory_from_records(records + [records[0]], outcomes, expected=(1, 2, 2))
    records[0]["utility_mean"] = 5
    with pytest.raises(ValueError, match="utility|Unknown"):
        inventory_from_records(records, outcomes, expected=(1, 2, 2))


def test_pca_is_centered_feature_level_not_outcome_level_and_averaging_commutes():
    e = np.array([[1, 0], [-1, 0], [0.8, 0.6], [-0.8, -0.6], [0, 1], [0, -1]], float)
    owner = np.array([0, 0, 1, 1, 2, 2])
    p = fit_pca(e, k=2)
    assert p["mean"] == pytest.approx(e.mean(axis=0))
    assert p["axes"][0][0] ** 2 > p["axes"][0][1] ** 2
    assert np.allclose(pool(transform(e, p), owner, 3), transform(pool(e, owner, 3), p))
    assert p["whiten"] is False and p["n_feature_rows"] == 6
    assert np.allclose(pool(e, owner, 3), 0)  # outcome-level PCA would lose the signal


def test_pca_training_rows_exclude_extreme_held_out_sentences_and_weighting_is_explicit():
    e = np.array([[1, 0], [0, 1], [0, -1], [-1, 0]], float)
    p = fit_pca(e[:3], k=2)
    assert p["mean"] == pytest.approx([1 / 3, 0])
    weighted = fit_pca(e[:3], k=2, weights=[0.5, 0.25, 0.25])
    assert weighted["mean"] == pytest.approx([0.5, 0])
    assert not np.allclose(p["mean"], weighted["mean"])


def test_linear_operator_matches_existing_training_only_ridge():
    from feature_space_pilot.utility_validation.analysis import fit_ridge, predict_ridge

    rng = np.random.default_rng(4)
    x = rng.normal(size=(9, 4))
    test = rng.normal(size=(3, 4))
    y = rng.normal(size=9)
    operator = linear_operator(x, test, alpha=10)
    assert np.allclose(
        operator @ y,
        predict_ridge(fit_ridge(x, y, alpha=10, minimum_count=0), test),
        atol=1e-11,
    )
    assert np.allclose(operator @ np.ones(9), 1)


def test_embedding_dimensions_normalization_and_missing_model_fail_closed(tmp_path):
    from feature_space_pilot.utility_validation.embedding_pca.embeddings import (
        validate_vectors,
        model_files,
    )

    x = np.zeros((2, 768))
    x[:, 0] = 1
    assert validate_vectors(x, 2, 768)["dimension"] == 768
    with pytest.raises(ValueError):
        validate_vectors(x, 2, 384)
    with pytest.raises(ValueError):
        validate_vectors(x * 2, 2, 768)
    with pytest.raises(ValueError):
        validate_vectors(x * np.nan, 2, 768)
    config = dict(
        output_root=str(tmp_path),
        models=dict(
            mpnet=dict(
                model_id="sentence-transformers/all-mpnet-base-v2",
                revision="a" * 40,
                dimension=768,
            )
        ),
    )
    with pytest.raises(FileNotFoundError):
        model_files(config, "mpnet", allow_download=False)
    assert not list(tmp_path.rglob("*.npy"))


def test_pc_stability_respects_signs_and_degenerate_subspaces():
    from feature_space_pilot.utility_validation.embedding_pca.semantic import (
        match_axes,
        axis_evidence,
    )

    ref = np.eye(3)
    other = np.array([[0, -1, 0], [1, 0, 0], [0, 0, -1]])
    matched = match_axes(ref, other)
    assert matched["matched_absolute_cosines"] == pytest.approx([1, 1, 1])
    theta = np.pi / 4
    rot = np.array(
        [
            [np.cos(theta), np.sin(theta), 0],
            [-np.sin(theta), np.cos(theta), 0],
            [0, 0, 1],
        ]
    )
    stable = match_axes(ref[:2], rot[:2])
    assert max(stable["principal_angles_degrees"]) < 1e-6
    assert max(stable["matched_absolute_cosines"]) < 0.8
    features = [
        dict(row_id=str(i), outcome_id=str(i), proposition="Verbatim " + str(i))
        for i in range(6)
    ]
    evidence = axis_evidence(np.arange(-3, 3), features, n=2)
    flipped = axis_evidence(-np.arange(-3, 3), features, n=2)
    assert [r["row_id"] for r in evidence["positive"]] == [
        r["row_id"] for r in flipped["negative"]
    ]
    assert all(r["proposition"].startswith("Verbatim") for r in evidence["near_zero"])


def test_nested_pca_selection_excludes_test_categories_and_null_refits_equivalently():
    from feature_space_pilot.utility_validation.embedding_pca.prediction import (
        RepresentationCache,
        nested_cv,
    )

    rng = np.random.default_rng(17)
    n = 16
    latent = np.linspace(-0.85, 0.85, n)
    e = np.column_stack([latent, np.sqrt(1 - latent**2), rng.normal(0, 0.03, n)])
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    owner = np.arange(n)
    y = e[:, 0] * 5
    groups = [str(i // 2) for i in range(n)]
    cache = RepresentationCache(e, owner, e, groups, max_k=2)
    result = nested_cv(
        cache,
        y,
        mode="pca",
        ks=[2],
        alphas=[0.1, 1],
        inner_splits=3,
        permutations=2,
        seed=4,
    )
    assert result["metrics"]["mae"] < 0.2
    changed = y.copy()
    changed[:2] += 10000
    other = nested_cv(
        cache,
        changed,
        mode="pca",
        ks=[2],
        alphas=[0.1, 1],
        inner_splits=3,
        permutations=0,
        seed=4,
    )
    assert result["predictions"][:2] == pytest.approx(other["predictions"][:2])
    first = next(f for f in result["folds"] if 0 in f["test"])
    assert not set(first["train"]) & set(first["test"])
    assert set(cache.pca(first["train"])["training_outcomes"]).isdisjoint(first["test"])
    order = result["permutation_orders"][0]
    permuted = nested_cv(
        cache,
        y[order],
        mode="pca",
        ks=[2],
        alphas=[0.1, 1],
        inner_splits=3,
        permutations=0,
        seed=4,
    )
    assert np.allclose(result["null_predictions"][0], permuted["predictions"])
    assert "null_mean_mae" in result["permutation_summary"]
    assert "permutation_tail_p_mae" in result["permutation_summary"]


def test_unsealed_targets_are_inaccessible(tmp_path):
    from feature_space_pilot.utility_validation.embedding_pca.prediction import (
        load_targets,
    )

    config = dict(
        output_root=str(tmp_path),
        run_id="unsealed",
        reconstruction_root=str(tmp_path / "do_not_read"),
    )
    with pytest.raises(ValueError, match="sealed"):
        load_targets(config)


def test_observed_preference_orientation_ties_and_triads():
    from feature_space_pilot.utility_validation.embedding_pca.preferences import (
        agreement_summary,
        reconstruct_triads,
    )
    from feature_space_pilot.utility_validation.feature_preference_validation import (
        pairwise_agreement,
        observed_graph,
    )

    def edge(a, b, p, kind="observed"):
        return dict(
            outcome_a=a,
            outcome_b=b,
            probability_a=p,
            observation_type=kind,
            split="training",
        )

    edges = [edge("a", "b", 0.8), edge("b", "c", 0.9), edge("c", "a", 0.6)]
    graph = observed_graph(
        edges + [edge("a", "d", 1, "pseudolabel")], ["a", "b", "c", "d"]
    )
    assert graph["observed_edges"] == 3 and graph["pseudolabel_edges"] == 1
    scores = dict(a=3, b=2, c=1)
    rows = pairwise_agreement(graph["edges"], scores)
    assert rows[-1]["predicted_direction"] == -1 and rows[-1]["correct"] is False
    summary = agreement_summary(rows)
    assert summary["conditional_accuracy"] == pytest.approx(2 / 3)
    tri = reconstruct_triads(edges, scores)
    assert (
        tri["observed"]["cycles"] == 1
        and tri["summary"]["fully_reconstructed_resolved_triads"] == 0
    )
    assert tri["rows"][0]["edges_correct"] == 2
    tied = pairwise_agreement(
        [edge("a", "b", 0.8), edge("b", "c", 0.5)], dict(a=1, b=1, c=0)
    )
    summary = agreement_summary(tied)
    assert summary["conditional_accuracy"] is None
    assert summary["observed_ties"] == 1 and summary["prediction_ties_on_resolved"] == 1
    assert summary["common_denominator_accuracy"] == 0.5
    assert reconstruct_triads(edges[:2], scores)["observed"]["eligible_triads"] == 0
    with pytest.raises(ValueError, match="observed"):
        reconstruct_triads([edge("a", "b", 1, "pseudolabel")], scores)


def test_joint_endpoint_categories_absent_from_every_fit():
    from feature_space_pilot.utility_validation.embedding_pca.preferences import (
        endpoint_partition,
    )
    from feature_space_pilot.utility_validation.embedding_pca.prediction import (
        RepresentationCache,
        query_predictions,
    )

    groups = [str(i // 2) for i in range(16)]
    train, test = endpoint_partition(groups, 0, 4)
    assert set(test) == {0, 1, 4, 5}
    rng = np.random.default_rng(4)
    e = rng.normal(size=(16, 3))
    e /= np.linalg.norm(e, axis=1, keepdims=True)
    cache = RepresentationCache(e, np.arange(16), e, groups, max_k=2)
    y = np.arange(16, dtype=float)
    args = dict(mode="pca", ks=[2], alphas=[0.1, 1], inner_splits=3, seed=5)
    pred, fit = query_predictions(cache, y, train, test, **args)
    changed = y.copy()
    changed[test] = 10000
    other, _ = query_predictions(cache, changed, train, test, **args)
    assert np.allclose(pred, other)
    assert set(fit["pca"]["training_feature_indices"]).isdisjoint(test)
    for inner in fit["inner_splits"]:
        assert set(inner["train"] + inner["test"]).isdisjoint(test)


def test_report_missing_baseline_stays_unavailable_and_paired_errors_are_grouped():
    from feature_space_pilot.utility_validation.embedding_pca.report import (
        paired_comparison,
    )

    groups = ["a", "a", "b", "b", "c", "c"]
    actual = np.arange(6, dtype=float)
    good = actual + 0.1
    bad = actual + 1
    result = paired_comparison(actual, good, bad, groups, resamples=50, seed=3)
    assert result["mae_difference"] == pytest.approx(-0.9)
    assert result["interval"] == pytest.approx([-0.9, -0.9])
    missing = paired_comparison(actual, good, None, groups, resamples=50, seed=3)
    assert missing["status"] == "unavailable" and missing["mae_difference"] is None
    assert missing["interval"] is None


def test_sentence_contributions_reconstruct_and_missing_outcomes_never_become_zero():
    from feature_space_pilot.utility_validation.analysis import fit_ridge, predict_ridge

    rng = np.random.default_rng(8)
    e = rng.normal(size=(18, 5))
    owner = np.repeat(np.arange(6), 3)
    pca = fit_pca(e[:12], k=3)
    scores = transform(e, pca)
    x = pool(scores, owner, 6)
    y = np.arange(6.0)
    model = fit_ridge(x[:4], y[:4], alpha=1, minimum_count=0)
    for i in [4, 5]:
        sentence_contributions = (
            (scores[owner == i] - model["mean"]) / model["scale"] * model["weights"] / 3
        )
        assert model["intercept"] + sentence_contributions.sum() == pytest.approx(
            predict_ridge(model, x[[i]])[0]
        )
        assert scores[owner == i].sum(axis=0) / 3 == pytest.approx(x[i])
    with pytest.raises(ValueError, match="Missing outcome"):
        pool(scores[owner != 5], owner[owner != 5], 6)


def test_input_and_ledger_hashes_detect_modifications(tmp_path):
    from feature_space_pilot.io import file_hash
    from feature_space_pilot.utility_validation.embedding_pca.inputs import (
        verify_preserved,
    )

    source = tmp_path / "source.json"
    ledger = tmp_path / "budget.jsonl"
    source.write_text("original")
    ledger.write_text("existing spending")
    config = dict(output_root=str(tmp_path), run_id="new")
    folder = tmp_path / "new"
    folder.mkdir()
    (folder / "input_audit.json").write_text(
        json.dumps(
            dict(
                source_hashes={str(source): file_hash(source)},
                ledger_hashes={str(ledger): file_hash(ledger)},
            )
        )
    )
    before = (source.read_bytes(), ledger.read_bytes())
    assert verify_preserved(config)["unchanged"] is True
    assert before == (source.read_bytes(), ledger.read_bytes())
    ledger.write_text("changed")
    with pytest.raises(ValueError, match="budget ledger changed"):
        verify_preserved(config)


def test_semantic_stages_never_open_targets_and_offline_replay_preserves_bytes(
    tmp_path, monkeypatch
):
    from feature_space_pilot.utility_validation.embedding_pca import semantic

    outcomes = [
        dict(
            outcome_id=str(i),
            outcome_text="Outcome " + str(i),
            source_category=str(i // 2),
            source_outcome_id=str(i + 10),
        )
        for i in range(4)
    ]
    records = [
        dict(
            job_id=f"{i}-{rep}",
            outcome_id=str(i),
            repetition=rep,
            features=["Exact </script> text " + str(i), "Other feature " + str(i)],
            usage=dict(response_id=f"r{i}-{rep}"),
        )
        for i in range(4)
        for rep in [1, 2]
    ]
    inventory = inventory_from_records(records, outcomes, expected=(4, 8, 16))
    rng = np.random.default_rng(6)

    def vectors(n):
        a = rng.normal(size=(n, 4))
        return a / np.linalg.norm(a, axis=1, keepdims=True)

    arrays = dict(features=vectors(16), outcomes=vectors(4), sanity=vectors(24))
    config = dict(
        output_root=str(tmp_path),
        run_id="synthetic",
        models=dict(mpnet=dict(model_id="fixture", revision="a" * 40, dimension=4)),
        exploratory_components=3,
        category_association_permutations=3,
        seed=8,
    )
    monkeypatch.setattr(semantic, "load_inventory", lambda c: inventory)
    monkeypatch.setattr(
        semantic, "load_vectors", lambda c, n: (arrays, dict(fixture=True))
    )
    monkeypatch.setattr(semantic, "REVIEW_PATH", tmp_path / "no_reviews.json")
    original_read = semantic.read

    def guarded_read(path):
        assert Path(path).name not in [
            "utilities.json",
            "pairwise.json",
            "sample_manifest.json",
        ]
        return original_read(path)

    monkeypatch.setattr(semantic, "read", guarded_read)
    result = semantic.interpret(config, seal=True)
    from feature_space_pilot.io import file_hash

    before = {str(p): file_hash(p) for p in tmp_path.rglob("*") if p.is_file()}
    assert semantic.interpret(config, seal=True) == result
    semantic.verify_seal(config)
    assert before == {str(p): file_hash(p) for p in tmp_path.rglob("*") if p.is_file()}
    html = Path(result["semantic_report"]).read_text()
    raw = html.split("const D=", 1)[1].split(", CSV=", 1)[0]
    decoded = json.loads(raw)
    assert decoded["features"][0]["proposition"] == "Exact </script> text 0"
    assert "</script> text" not in raw
    seal_path = tmp_path / "synthetic/semantic_seal.json"
    seal = json.loads(seal_path.read_text())
    report = Path(seal["folder"]) / "pc_evidence.json"
    # Mutating an actual sealed artifact must be detected before target access.
    evidence = Path(seal["folder"]) / "mpnet/pc_evidence.json"
    evidence.write_text("[]")
    with pytest.raises(ValueError, match="changed"):
        semantic.verify_seal(config)


def test_fresh_embedding_replay_worker_needs_no_utility_or_preference_data(
    tmp_path, monkeypatch
):
    import runpy
    import sys
    from types import SimpleNamespace

    worker = runpy.run_path("scripts/verify_utility_embedding_pca.py")["inference"]

    def unit(n):
        return np.tile([1.0, 0.0], (n, 1)).astype(np.float32)

    inventory = dict(
        features=[dict(proposition="A feature")],
        outcomes=[dict(outcome_text="An outcome")],
    )

    class LocalModel:
        def __init__(self, *args, **kwargs):
            assert kwargs["local_files_only"] is True

        def eval(self):
            pass

        def encode(self, texts, **kwargs):
            return unit(len(texts))

    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            set_num_threads=lambda x: None,
            manual_seed=lambda x: None,
            use_deterministic_algorithms=lambda x: None,
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(SentenceTransformer=LocalModel),
    )
    monkeypatch.setitem(worker.__globals__, "load_inventory", lambda c: inventory)
    monkeypatch.setitem(
        worker.__globals__, "model_files", lambda *a, **k: (tmp_path, {})
    )
    monkeypatch.setitem(
        worker.__globals__,
        "load_vectors",
        lambda *a: ({"features": unit(1), "outcomes": unit(1), "sanity": unit(24)}, {}),
    )

    def forbid_labels(path):
        raise AssertionError(
            "Inference must not read targets or preference files: " + str(path)
        )

    monkeypatch.setitem(worker.__globals__, "read", forbid_labels)
    config = dict(
        models={"mpnet": {}},
        torch_threads=1,
        seed=1,
        embedding_batch_size=16,
        numeric_tolerances={"replay_absolute": 1e-7},
    )
    assert worker(config)["mpnet"]["features"]["max_absolute_difference"] == 0


def test_report_revision_index_preserves_prior_pointer_content(tmp_path):
    from feature_space_pilot.utility_validation.embedding_pca.report import point_report
    from feature_space_pilot.io import digest

    config = dict(output_root=str(tmp_path), run_id="new")
    run = tmp_path / "new"
    first = dict(folder="first", manifest_hash="a")
    second = dict(folder="second", manifest_hash="b")
    point_report(config, first)
    point_report(config, second)
    assert json.loads((run / "final_report_pointer.json").read_text()) == second
    assert (
        json.loads(
            (run / "report_pointer_history" / f"{digest(first)}.json").read_text()
        )
        == first
    )
    assert (
        json.loads(
            (run / "report_pointer_history" / f"{digest(second)}.json").read_text()
        )
        == second
    )
    before = {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()}
    point_report(config, second)
    assert before == {str(p): p.read_bytes() for p in run.rglob("*") if p.is_file()}
