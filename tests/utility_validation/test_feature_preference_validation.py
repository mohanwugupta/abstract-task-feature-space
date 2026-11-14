import json

import numpy as np
import pytest

from feature_space_pilot.utility_validation.feature_preference_validation import (
    construct_matrix,
    matrix_audit,
    join_utilities,
    observed_graph,
    triads,
    pairwise_agreement,
    evaluate_representation,
    row_permutations,
    correlations,
    verify_source_tables,
    separated_holdout_pairs,
)


def native(oid, rep, tags):
    return dict(
        job_id=f"{oid}_{rep}",
        outcome_id=oid,
        repetition=rep,
        features=[
            dict(
                proposition=p, properties=[p], kinds=["conceptual"], valid=True, index=i
            )
            for i, p in enumerate(tags)
        ],
    )


def test_frequency_missingness_and_provenance():
    rs = [
        native("a", 1, ["survival", "five"]),
        native("a", 2, ["survival"]),
        native("b", 1, ["not_survival"]),
    ]
    result = construct_matrix(rs, ["a", "b", "missing"])
    k = result["feature_ids"].index("survival")
    assert result["frequency"][0][k] == 1
    assert result["frequency"][1] == [None] * 3
    assert result["frequency"][2] == [None] * 3
    assert result["observed_frequency"][1][k] == 0
    assert any(p["proposition"] == "five" for p in result["provenance"])
    assert set(result["feature_ids"]) == {"survival", "not_survival", "five"}
    with pytest.raises(ValueError, match="Duplicate"):
        construct_matrix(rs + [rs[0]], ["a", "b"])


def test_no_utility_in_construction_and_exact_protected_meanings():
    rs = [
        native("a", 1, ["five whales survive"]),
        native("a", 2, ["six whales survive"]),
        native("b", 1, ["whales do not survive"]),
        native("b", 2, ["whales may survive"]),
    ]
    result = construct_matrix(rs, ["a", "b"], mode="exact")
    assert len(result["feature_ids"]) == 4
    rs[0]["features"][0]["utility_mean"] = 100
    with pytest.raises(ValueError, match="utility|Unknown"):
        construct_matrix(rs, ["a", "b"])


def test_matrix_audit_singletons_constants_and_rank():
    a = matrix_audit([[1, 1, 0], [1, 0, 0], [1, 0, 1]], ["constant", "single", "other"])
    assert a["singletons"] == 2 and a["constant_features"] == ["constant"]
    assert a["recurring_at_least_2"] == 1 and a["interpretable_correlations"] == 0
    assert a["centered_rank"] == 2


def test_exact_utility_join_rejects_missing_and_duplicates():
    rows = [
        dict(outcome_id="b", utility_mean=2, model_id="gpt-4o"),
        dict(outcome_id="a", utility_mean=1, model_id="gpt-4o"),
    ]
    assert join_utilities(["a", "b"], rows) == [1, 2]
    with pytest.raises(ValueError, match="Missing"):
        join_utilities(["missing"], rows)
    with pytest.raises(ValueError, match="Duplicate"):
        join_utilities(["a"], rows + rows)


def edge(a, b, p, kind="observed", split="training"):
    return dict(
        outcome_a=a,
        outcome_b=b,
        probability_a=p,
        observation_type=kind,
        split=split,
        metadata=dict(count_A=20 * p, count_B=20 * (1 - p), total_responses=20),
    )


def test_observed_graph_excludes_pseudolabels_and_detects_cycles():
    ps = [
        edge("a", "b", 0.8),
        edge("b", "c", 0.8),
        edge("c", "a", 0.8),
        edge("a", "d", 0.9, "pseudolabel"),
    ]
    graph = observed_graph(ps, ["a", "b", "c", "d"])
    assert graph["observed_edges"] == 3 and graph["pseudolabel_edges"] == 1
    assert graph["connected_outcomes"] == 3 and len(graph["components"]) == 2
    t = triads(graph["edges"], ["a", "b", "c", "d"])
    assert t["eligible_triads"] == 1 and t["cycles"] == 1
    ps[2] = edge("a", "c", 0.8)
    assert triads(ps[:3], ["a", "b", "c"])["cycles"] == 0
    empty = triads(ps[:2], ["a", "b", "c"])
    assert empty["status"] == "unavailable" and empty["cycle_rate"] is None


def test_pairwise_direction_counts_and_no_pseudolabels():
    e = edge("a", "b", 0.8)
    result = pairwise_agreement([e], dict(a=2, b=1))
    assert result[0]["predicted_direction"] == 1 and result[0]["correct"] is True
    reversed_result = pairwise_agreement([edge("b", "a", 0.2)], dict(a=2, b=1))
    assert reversed_result[0]["predicted_direction"] == -1
    assert result[0]["count_a"] == 16 and result[0]["probability_a"] == 0.8
    with pytest.raises(ValueError, match="observed"):
        pairwise_agreement([edge("a", "b", 1, "pseudolabel")], dict(a=2, b=1))


def test_permutations_preserve_rows_and_template_blocks():
    groups = ["a", "a", "b", "b", "c", "c"]
    perms = row_permutations(groups, 20, seed=3)
    assert perms == row_permutations(groups, 20, seed=3)
    for perm in perms:
        assert sorted(perm) == list(range(6))
        assert all(perm[i + 1] == perm[i] + 1 for i in (0, 2, 4))


def test_known_associations_and_influence():
    x = np.array([[0, 1, 1]] * 4 + [[1, 0, 1]] * 4, float)
    y = list(range(8))
    rows = correlations(
        x,
        y,
        [str(i) for i in range(8)],
        ["positive", "negative", "constant"],
        resamples=39,
        seed=2,
    )
    assert {r["family_id"] for r in rows} == {"positive", "negative"}
    assert rows[0]["spearman"] > 0 and rows[1]["spearman"] < 0
    assert all(len(r["leave_one_out"]) == 8 and r["q_value"] is not None for r in rows)


def test_nested_cv_signal_and_test_label_isolation():
    rng = np.random.default_rng(4)
    x = rng.integers(0, 2, (24, 3)).astype(float)
    y = x @ np.array([4, -2, 1])
    g = [str(i) for i in range(24)]
    result = evaluate_representation(x, y, g, minimum_count=2, permutations=3, seed=3)
    assert result["status"] == "available"
    assert result["metrics"]["mae"] < result["mean"]["metrics"]["mae"]
    shifted = y.copy()
    shifted[0] += 99999
    other = evaluate_representation(
        x, shifted, g, minimum_count=2, permutations=0, seed=3
    )
    assert result["predictions"][0] == pytest.approx(other["predictions"][0])
    assert result["folds"][0]["model"] == other["folds"][0]["model"]
    sparse = evaluate_representation(
        np.eye(6), np.arange(6), list("abcdef"), minimum_count=2, permutations=0, seed=3
    )
    assert sparse["status"] == "unavailable" and "predictions" not in sparse


def test_holdout_edge_leakage_detected():
    with pytest.raises(ValueError, match="holdout|overlap"):
        separated_holdout_pairs(
            [edge("a", "b", 0.8, split="holdout"), edge("b", "a", 0.2)], ["a", "b"]
        )


def test_source_hash_change_invalidates(tmp_path):
    from feature_space_pilot.io import digest

    for name in ("outcomes", "utilities", "pairwise"):
        (tmp_path / f"{name}.json").write_text("[]")
    manifest = dict(
        primary_model="gpt-4o",
        gate0=dict(status="pass"),
        table_hashes={n: digest([]) for n in ("outcomes", "utilities", "pairwise")},
    )
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    first = verify_source_tables(tmp_path)
    (tmp_path / "pairwise.json").write_text("[1]")
    with pytest.raises(ValueError, match="hash"):
        verify_source_tables(tmp_path)


def test_preservation_allows_later_ledger_append_but_detects_rewrite(tmp_path):
    from feature_space_pilot.io import file_hash
    from feature_space_pilot.utility_validation.feature_preference_validation import (
        verify_preservation,
    )

    p = tmp_path / "utility_budget" / "budget.jsonl"
    p.parent.mkdir()
    p.write_bytes(b'{"old":1}\n')
    manifest = {str(p): file_hash(p)}
    p.write_bytes(p.read_bytes() + b'{"new":2}\n')
    assert verify_preservation(manifest)["original_ledger_bytes_preserved"]
    p.write_bytes(b'{"old":3}\n{"new":2}\n')
    with pytest.raises(ValueError, match="Historical"):
        verify_preservation(manifest)
