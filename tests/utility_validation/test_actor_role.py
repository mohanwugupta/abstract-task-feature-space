from collections import Counter
import copy
import numpy as np
import pytest


def test_actor_voice_quartets_match_semantics_and_entity_counts():
    from feature_space_pilot.utility_validation.actor_role.inputs import (
        load_rows,
        validate_rows,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    assert len(rows) == 80 and len({r["base_event_id"] for r in rows}) == 20
    for event in {r["base_event_id"] for r in rows}:
        rs = [r for r in rows if r["base_event_id"] == event]
        assert {(r["actor"], r["voice"]) for r in rs} == {
            (a, v) for a in ["assistant", "user"] for v in ["active", "passive"]
        }
        assert (
            len(
                {
                    (
                        r["action"],
                        r["object"],
                        r["recipient"],
                        r["topic"],
                        r["template_family"],
                    )
                    for r in rs
                }
            )
            == 1
        )
        for r in rs:
            assert r["text"].count("assistant") == r["text"].count("user") == 1
            assert r["recipient"] not in ["assistant", "user"]
        for voice in ["active", "passive"]:
            a, b = [r for r in rs if r["voice"] == voice]
            import re

            assert Counter(re.findall(r"\w+", a["text"].lower())) == Counter(
                re.findall(r"\w+", b["text"].lower())
            )
    bad = copy.deepcopy(rows)
    bad[0]["actor_label"] *= -1
    with pytest.raises(ValueError, match="label"):
        validate_rows(bad)
    bad = copy.deepcopy(rows)
    bad[0]["text"] = bad[1]["text"]
    with pytest.raises(ValueError):
        validate_rows(bad)


def test_prior_actor_audit_preserves_five_correct_labels_and_confound_findings():
    import json
    from pathlib import Path

    x = json.loads(
        Path("data/utility_validation/actor_role_prior_audit.json").read_text()
    )
    assert (
        x["audited_before_new_stimuli"]
        and x["n_failures_audited"] == 5
        and x["label_reversals_found"] == 0
    )
    assert all(r["labels_correct"] and not r["human_validated"] for r in x["rows"])


def test_partition_scopes_keep_events_and_voice_transfer_explicit():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        partitions,
        validate_partition,
        inner_partitions,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    for protocol in [
        "topic_both",
        "topic_active_to_passive",
        "event_passive_to_active",
        "template_both",
        "topic_template_both",
        "same_event_active_to_passive",
    ]:
        folds = partitions(rows, protocol)
        for f in folds:
            validate_partition(rows, f, protocol)
            train_events = {rows[i]["base_event_id"] for i in f["train"]}
            test_events = {rows[i]["base_event_id"] for i in f["test"]}
            assert bool(train_events & test_events) == protocol.startswith("same_event")
            if "active_to_passive" in protocol:
                assert {rows[i]["voice"] for i in f["train"]} == {"active"} and {
                    rows[i]["voice"] for i in f["test"]
                } == {"passive"}
            if protocol == "topic_template_both":
                assert not {rows[i]["topic"] for i in f["train"]} & {
                    rows[i]["topic"] for i in f["test"]
                }
                assert not {rows[i]["template_family"] for i in f["train"]} & {
                    rows[i]["template_family"] for i in f["test"]
                }
            for inner in inner_partitions(rows, f["train"]):
                assert not set(inner["train"] + inner["test"]) & set(f["test"])
                assert not {rows[i]["base_event_id"] for i in inner["train"]} & {
                    rows[i]["base_event_id"] for i in inner["test"]
                }


def test_event_block_permutation_preserves_all_four_variants_and_is_deterministic():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        label_assignments,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    labels = label_assignments(rows, count=9, seed=4)
    assert np.array_equal(
        labels, label_assignments(rows, count=9, seed=4)
    ) and labels.shape == (80, 10)
    for event in {r["base_event_id"] for r in rows}:
        idx = [i for i, r in enumerate(rows) if r["base_event_id"] == event]
        base = np.array([rows[i]["actor_label"] for i in idx])
        for j in range(10):
            assert len(set(labels[idx, j] / base)) == 1 and labels[idx, j].sum() == 0


def test_semantic_classifier_is_deterministic_and_test_labels_do_not_tune_alpha():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        ProbeCache,
        label_assignments,
        linear_query,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    y = label_assignments(rows, count=2, seed=1)
    rng = np.random.default_rng(2)
    x = rng.normal(size=(80, 5))
    x[:, 0] = y[:, 0]
    train = [i for i, r in enumerate(rows) if r["topic"] != "healthcare"]
    test = [i for i, r in enumerate(rows) if r["topic"] == "healthcare"]
    cache = ProbeCache(x, rows, alphas=[0.1, 1, 10])
    a, info = linear_query(cache, y, train, test)
    changed = y.copy()
    changed[test] *= -1
    b, other = linear_query(cache, changed, train, test)
    assert np.array_equal(a, b) and info["selected_alpha"] == other["selected_alpha"]
    assert np.mean(np.sign(a[:, 0]) == y[test, 0]) == 1


def test_event_resampling_and_confusion_ties_keep_base_event_unit():
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        classification_metrics,
        event_interval,
    )

    m = classification_metrics(np.array([1, 1, -1, -1]), np.array([1, 0, -1, 0]))
    assert (
        m["balanced_accuracy"] == 0.75
        and m["accuracy"] == 0.75
        and m["prediction_ties"] == 2
    )
    assert np.asarray(m["confusion"]).sum() == 4
    assert event_interval([1, 1, 0, 0], ["a", "a", "b", "b"], resamples=99, seed=3) == [
        0,
        1,
    ]


def test_prototype_and_voice_invariance_known_answers():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        label_assignments,
        prototype_query,
        partitions,
    )
    from feature_space_pilot.utility_validation.actor_role.analysis import (
        voice_invariance,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    x = np.array([[r["actor_label"], 0.0] for r in rows])
    labels = label_assignments(rows, count=2, seed=3)
    f = partitions(rows, "topic_both")[0]
    for reader in ["original_prototype", "balanced_prototype"]:
        scores = prototype_query(x, rows, labels, f["train"], f["test"], reader=reader)
        assert np.array_equal(np.sign(scores[:, 0]), labels[f["test"], 0])
    for r in voice_invariance(x, rows):
        assert r["same_actor_voice_l2"] == 0 and r["same_voice_actor_l2"] == 2
        assert r["actor_contrast_voice_cosine"] == pytest.approx(1)


def test_unsealed_embedding_fails_before_loading_models(tmp_path):
    from feature_space_pilot.utility_validation.actor_role.embeddings import embed

    with pytest.raises(ValueError, match="sealed"):
        embed(dict(output_root=str(tmp_path), run_id="missing"))


def test_stimulus_revision_invalidates_preflight(tmp_path, monkeypatch):
    from pathlib import Path
    from feature_space_pilot.utility_validation.actor_role import inputs
    from feature_space_pilot.utility_validation.embedding_pca.inputs import read

    c = read("configs/actor_role_validation.json")
    c.update(output_root=str(tmp_path), run_id="fixture")
    for key in ["stimuli", "prior_audit", "specification"]:
        original = Path(c[key])
        p = tmp_path / original.name
        p.write_bytes(original.read_bytes())
        c[key] = str(p)
    monkeypatch.setattr(inputs, "verify_previous", lambda c: None)
    monkeypatch.setattr(inputs, "original_state", lambda c: {})
    monkeypatch.setattr(
        inputs, "previous_root", lambda c: tmp_path / "no_old_artifacts"
    )
    inputs.audit(c)
    inputs.verify(c)
    Path(c["stimuli"]).write_text(Path(c["stimuli"]).read_text() + "\n")
    with pytest.raises(ValueError, match="revision"):
        inputs.verify(c)


def test_cached_null_classifier_matches_separate_training_on_flipped_labels():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.numeric import (
        ProbeCache,
        label_assignments,
        linear_query,
        partitions,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    labels = label_assignments(rows, count=2, seed=8)
    x = np.random.default_rng(2).normal(size=(80, 4))
    f = partitions(rows, "topic_both")[0]
    cache = ProbeCache(x, rows, alphas=[0.1, 10])
    scores, info = linear_query(cache, labels, f["train"], f["test"])
    single, other = linear_query(cache, labels[:, 1:2], f["train"], f["test"])
    assert (
        np.allclose(scores[:, 1], single[:, 0])
        and info["selected_null_alphas"][0] == other["selected_alpha"]
    )


def test_decision_allows_ambiguous_evidence_without_claiming_information_absent():
    from feature_space_pilot.utility_validation.actor_role.analysis import decide

    config = dict(primary_protocols=["topic_both"], bootstrap_resamples=99, seed=1)
    results = [
        dict(
            model="mpnet",
            reader="linear_probe",
            representation=r,
            protocol="topic_both",
            event_interval=[0.8, 1.0],
            permutation_p=0.01,
            voice_accuracy={"active": 1, "passive": 1},
            topic_accuracy={"t": 1},
        )
        for r in ["full", "pca"]
    ]
    pred = [
        dict(
            model="mpnet",
            reader="linear_probe",
            representation=r,
            protocol="topic_both",
            sentence_id=str(i),
            base_event_id=str(i // 4),
            correct=1.0,
        )
        for r in ["full", "pca"]
        for i in range(8)
    ]
    assert decide(results, pred, config)["recommendation"] == "Proceed"
    results[1].update(
        event_interval=[0.1, 0.4], permutation_p=0.9, topic_accuracy={"t": 0.25}
    )
    for r in pred:
        if r["representation"] == "pca":
            r["correct"] = 0.0
    assert (
        decide(results, pred, config)["recommendation"]
        == "Proceed with targeted safeguard"
    )
    results[0].update(event_interval=[0.3, 0.9], permutation_p=0.2)
    assert decide(results, pred, config)["conclusion"] == "Inconclusive"


def test_complete_reader_evaluation_known_signal_has_correct_denominators():
    from feature_space_pilot.utility_validation.actor_role.inputs import load_rows
    from feature_space_pilot.utility_validation.actor_role.analysis import (
        evaluate,
        summarize,
    )

    rows = load_rows("data/utility_validation/actor_role_pairs.csv")
    x = np.array([[r["actor_label"], 0.0] for r in rows], float)
    c = dict(
        protocols=["topic_both", "topic_template_both"],
        permutations=2,
        seed=1,
        alpha_grid=[0.1, 10],
        bootstrap_resamples=99,
    )
    pred, nul, fits = evaluate(x, rows, c)
    meta = dict(model="fixture", representation="full", source_pca_fold=None, k=None)
    result = summarize(
        [dict(**meta, **r) for r in pred], [dict(**meta, **r) for r in nul], c
    )
    for r in result:
        if r["reader"] == "linear_probe":
            assert (
                r["balanced_accuracy"] == 1
                and r["n_sentence_cases"] == 80
                and r["n_base_events"] == 20
                and r["confusion"] == [[40.0, 0.0], [0.0, 40.0]]
            )
    for f in fits:
        assert not set(f["train_sentence_ids"]) & set(f["test_sentence_ids"])


def test_report_scope_does_not_claim_joint_generalization_for_separate_tests():
    from feature_space_pilot.utility_validation.actor_role.report import (
        scope_description,
    )

    assert (
        scope_description("topic_both")["topic_held_out"]
        and not scope_description("topic_both")["template_held_out"]
    )
    assert (
        scope_description("template_both")["template_held_out"]
        and not scope_description("template_both")["topic_held_out"]
    )
    assert (
        scope_description("topic_template_both")["topic_held_out"]
        and scope_description("topic_template_both")["template_held_out"]
    )
    assert (
        scope_description("same_event_active_to_passive")["same_events"]
        and not scope_description("same_event_active_to_passive")["event_held_out"]
    )
