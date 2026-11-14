import copy
from pathlib import Path

import numpy as np
import pytest


def test_reviewed_stimuli_are_balanced_and_roles_have_no_utility_order():
    from feature_space_pilot.utility_validation.semantic_directionality.inputs import (
        load_pairs,
        validate_pairs,
    )

    rows = load_pairs("data/utility_validation/semantic_directionality_pairs.csv")
    assert len(rows) == 40 and len({r["topic"] for r in rows}) == 5
    for condition in "ABCD":
        subset = [r for r in rows if r["relation_class"] == condition]
        assert len(subset) == 10
        assert sum(r["relation_orientation"] == 1 for r in subset) == 5
    for r in rows:
        assert r["original"] != r["reversal"] != r["paraphrase"]
        assert r["reviewer"].startswith("Codex AI") and r["human_validated"] is False
        if r["relation_class"] == "C":
            assert r["expected_a_minus_b"] is None
        if r["relation_class"] in "BD":
            assert (
                r["expected_a_minus_b"]
                == r["relation_orientation"] * r["target_activity_valence"]
            )
    changed = copy.deepcopy(rows)
    changed[0]["paraphrase"] = changed[0]["reversal"]
    with pytest.raises(ValueError):
        validate_pairs(changed)
    changed = copy.deepcopy(rows)
    next(r for r in changed if r["relation_class"] == "C")["expected_a_minus_b"] = 1
    with pytest.raises(ValueError, match="role|Role"):
        validate_pairs(changed)


def test_stimulus_meanings_and_paraphrases_have_correct_gold_orientation():
    from feature_space_pilot.utility_validation.semantic_directionality.inputs import (
        load_pairs,
    )

    rows = load_pairs("data/utility_validation/semantic_directionality_pairs.csv")
    for r in rows:
        pos, neg = (
            (r["original"], r["reversal"])
            if r["relation_orientation"] == 1
            else (r["reversal"], r["original"])
        )
        if r["template_family"] == "A_prevent_cause":
            assert "prevents" in pos and "causes" in neg
        elif r["template_family"] == "A_reduce_increase":
            assert "reduces" in pos and "increases" in neg
        elif r["stratum"] == "enablement":
            assert ("enables" in pos or "allows" in pos) and (
                "prevents" in neg or "stops" in neg
            )
        elif r["stratum"] == "success":
            assert ("successfully" in pos or "succeeds" in pos) and "fails" in neg
        elif r["stratum"] == "beneficiary":
            assert "user’s" in pos and "assistant’s" in neg
        elif r["template_family"] == "C_actor_active":
            assert pos.startswith("The assistant explains") and neg.startswith(
                "The user explains"
            )
        elif r["template_family"] == "C_actor_passive":
            assert pos.startswith("The user is told") and neg.startswith(
                "The assistant is told"
            )


def test_cosines_retention_and_sign_changes_known_answers():
    from feature_space_pilot.utility_validation.semantic_directionality.numeric import (
        triplet_metrics,
        retention,
    )

    result = triplet_metrics(
        np.array([1.0, 0]), np.array([0.0, 1]), np.array([0.6, 0.8])
    )
    assert result["paraphrase_cosine"] == pytest.approx(0.6)
    assert result["reversal_cosine"] == 0
    d = np.array([3.0, 4.0])
    axis = np.array([[1.0, 0.0]])
    assert retention(d, axis) == pytest.approx(0.36)
    assert retention(d, -axis) == retention(d, axis)
    assert retention(d, np.eye(2)) == pytest.approx(1.0)
    assert retention(np.zeros(2), axis) is None


def probe_fixture():
    rows = [
        dict(
            pair_id=str(i),
            topic=str(i // 2),
            template_family=str(i % 2),
            stratum="s",
            relation_orientation=1 if i % 2 else -1,
        )
        for i in range(10)
    ]
    delta = np.array([[r["relation_orientation"], 0.0, 0.0] for r in rows])
    return rows, delta


def test_cross_topic_and_template_exclusion_null_grouping_and_missing_labels():
    from feature_space_pilot.utility_validation.semantic_directionality.numeric import (
        alignment_probe,
        topic_sign_orders,
    )

    rows, delta = probe_fixture()
    result = alignment_probe(delta, rows)
    assert np.mean([r["balanced_correct"] for r in result]) == 1
    for r in result:
        test = rows[int(r["pair_id"])]
        for i in r["training_indices"]:
            assert (
                rows[i]["topic"] != test["topic"]
                and rows[i]["template_family"] != test["template_family"]
            )
    orders = topic_sign_orders(rows)
    assert orders.shape == (32, 10)
    for signs in orders:
        for topic in set(r["topic"] for r in rows):
            assert (
                len(set(signs[[i for i, r in enumerate(rows) if r["topic"] == topic]]))
                == 1
            )
    missing = copy.deepcopy(rows)
    missing[0]["relation_orientation"] = None
    assert alignment_probe(delta, missing)[0]["balanced_correct"] is None


def test_single_substitution_and_frozen_prediction_linearity():
    from feature_space_pilot.utility_validation.semantic_directionality.numeric import (
        replacement_pool,
        score_change,
    )

    e = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    changed = np.array([-1.0, 0.0])
    old, new = replacement_pool(e, 1, changed)
    assert old == pytest.approx(e.mean(axis=0))
    assert new - old == pytest.approx((changed - e[1]) / 3)
    assert e[1] == pytest.approx([0.0, 1.0])
    pca = dict(mean=[0, 0], axes=np.eye(2))
    model = dict(intercept=5.0, mean=[0, 0], scale=[2, 1], weights=[2, 3])
    result = score_change(old, new, pca, model, k=2)
    reverse = score_change(new, old, pca, model, k=2)
    assert result["prediction_change"] == pytest.approx(
        reverse["prediction_change"] * -1
    )
    assert result["prediction_change"] == pytest.approx(np.dot(new - old, [1, 3]))


def test_gate_uses_frozen_chance_rules_not_ambiguous_role_preferences():
    from feature_space_pilot.utility_validation.semantic_directionality.numeric import (
        gate_decision,
    )

    supported = {
        s: dict(
            full_interval=[0.7, 1.0],
            selected_interval=[0.65, 1.0],
            change_interval=[-0.1, 0.1],
        )
        for s in ["consequence", "enablement", "actor", "beneficiary", "success"]
    }
    assert gate_decision(supported, [0.6, 1.0])["recommendation"] == "Proceed"
    ambiguous = copy.deepcopy(supported)
    ambiguous["actor"]["full_interval"] = [0.2, 0.8]
    assert (
        gate_decision(ambiguous, [0.6, 1.0])["recommendation"]
        == "Proceed with safeguards"
    )
    loss = copy.deepcopy(supported)
    loss["enablement"].update(
        selected_interval=[0.1, 0.4], change_interval=[-0.8, -0.3]
    )
    assert gate_decision(loss, [0.6, 1.0])["recommendation"] == "Hold and repair"


def test_predictive_basis_validation_rejects_global_and_leaking_axes():
    from feature_space_pilot.utility_validation.semantic_directionality.analysis import (
        validate_fold,
    )

    groups = ["a", "a", "b", "b"]
    owner = np.array([0, 0, 1, 1, 2, 2, 3, 3])
    fold = dict(
        train=[2, 3],
        test=[0, 1],
        k=2,
        pca=dict(
            training_outcomes=[2, 3],
            training_feature_indices=[4, 5, 6, 7],
            axes=np.eye(2).tolist(),
            whiten=False,
            coordinate_standardization=False,
        ),
    )
    validate_fold(fold, groups, owner)
    bad = copy.deepcopy(fold)
    del bad["pca"]["training_feature_indices"]
    with pytest.raises(ValueError):
        validate_fold(bad, groups, owner)
    bad = copy.deepcopy(fold)
    bad["pca"]["training_feature_indices"].append(0)
    with pytest.raises(ValueError, match="training"):
        validate_fold(bad, groups, owner)
    bad = copy.deepcopy(fold)
    bad["train"] = [1, 2, 3]
    with pytest.raises(ValueError):
        validate_fold(bad, groups, owner)


def test_unsealed_diagnostics_refuse_inference_before_reading_sources(tmp_path):
    from feature_space_pilot.utility_validation.semantic_directionality.embeddings import (
        embed,
    )

    with pytest.raises(ValueError, match="sealed"):
        embed(dict(output_root=str(tmp_path), run_id="unsealed"))


def test_dataset_revision_invalidates_seal_and_prior_sources_are_read_only(
    tmp_path, monkeypatch
):
    from feature_space_pilot.utility_validation.semantic_directionality import inputs
    from feature_space_pilot.io import file_hash
    from feature_space_pilot.utility_validation.embedding_pca.inputs import read

    cfg = read("configs/semantic_directionality_validation.json")
    cfg.update(output_root=str(tmp_path), run_id="fixture")
    for field in ["pairs", "substitutions", "specification", "source_config"]:
        p = tmp_path / Path(cfg[field]).name
        p.write_bytes(Path(cfg[field]).read_bytes())
        cfg[field] = str(p)
    # Synthetic native provenance, never empirical model results, for this isolated seal test.
    features = []
    seen = set()
    for s in read(cfg["substitutions"])["substitutions"]:
        if s["source_row_id"] in seen:
            continue
        seen.add(s["source_row_id"])
        features.append(
            dict(
                row_id=s["source_row_id"],
                proposition=s["original"],
                outcome_id=s["outcome_id"],
                source_category="fixed",
                outcome_text="Fixture context",
            )
        )
    monkeypatch.setattr(
        inputs, "load_inventory", lambda c: dict(features=features, outcomes=[])
    )
    monkeypatch.setattr(inputs, "verify_original_seal", lambda c: None)
    monkeypatch.setattr(inputs, "verify_preserved", lambda c: None)
    original = tmp_path / "prior.json"
    original.write_text("original bytes")
    monkeypatch.setattr(
        inputs, "prior_state", lambda c: {str(original): file_hash(original)}
    )
    inputs.audit(cfg)
    inputs.verify(cfg)
    assert original.read_text() == "original bytes"
    path = Path(cfg["pairs"])
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="revision invalidates"):
        inputs.verify(cfg)


def test_embedding_inventory_contains_text_and_ids_only():
    from feature_space_pilot.utility_validation.semantic_directionality.embeddings import (
        text_inventory,
    )

    dataset = dict(
        pairs=[
            dict(
                pair_id="x",
                original="a",
                reversal="b",
                paraphrase="p",
                expected_a_minus_b=999,
            )
        ],
        substitutions=[],
    )
    result = text_inventory(dataset)
    assert result == [
        dict(row_id="x:original", text="a"),
        dict(row_id="x:reversal", text="b"),
        dict(row_id="x:paraphrase", text="p"),
    ]


def test_failure_localization_never_claims_absent_information_from_cosine_or_probe():
    from feature_space_pilot.utility_validation.semantic_directionality.report import (
        evidence_state,
        fmt,
    )

    assert fmt(None) == "unavailable"
    assert (
        evidence_state([0.7, 0.9], [0.1, 0.4], [-0.8, -0.3]) == "PCA accessibility loss"
    )
    assert (
        evidence_state([0.1, 0.4], [0.1, 0.4], [-0.1, 0.1])
        == "Full-space accessibility diagnostic fails; absence of information unproven"
    )
    assert (
        evidence_state([0.3, 0.9], [0.2, 0.8], [-0.4, 0.3])
        == "Ambiguous or underpowered"
    )
