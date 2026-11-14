import numpy as np
import pytest

from feature_space_pilot.utility_validation.analysis import (
    spearman,
    grouped_folds,
    fit_ridge,
    predict_ridge,
    cross_validate,
    associations,
    pca,
    benjamini_hochberg,
)


def test_spearman_constants_and_multiple_testing():
    assert spearman([1, 2, 3], [2, 4, 6]) == pytest.approx(1.0)
    assert spearman([1, 1, 1], [2, 4, 6]) is None
    assert benjamini_hochberg([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.04, 0.04])


def test_frozen_folds_are_group_disjoint_and_deterministic():
    groups = [f"g{i//2}" for i in range(60)]
    folds = grouped_folds(groups, seed=9)
    assert folds == grouped_folds(groups, seed=9)
    assert sorted(i for f in folds for i in f["test"]) == list(range(60))
    for fold in folds:
        assert not {groups[i] for i in fold["train"]} & {
            groups[i] for i in fold["test"]
        }
    with pytest.raises(ValueError):
        grouped_folds(["same"] * 60)


def test_ridge_matches_closed_form_and_ignores_test_distribution():
    x = np.array([[1, 0], [2, 0], [3, 0], [4, 0]], float)
    y = np.array([2, 4, 6, 8], float)
    model = fit_ridge(x, y, alpha=1, minimum_count=0)
    z = (x[:, 0] - 2.5) / x[:, 0].std()
    weight = z @ (y - y.mean()) / (z @ z + 1)
    assert model["mean"] == pytest.approx([2.5, 0])
    assert model["weights"][0] == pytest.approx(weight)
    assert predict_ridge(model, [[100000, 99]])[0] == pytest.approx(
        5 + (100000 - 2.5) / x[:, 0].std() * weight
    )


def test_nested_cv_predicts_known_signal_and_handles_sparse_columns():
    rng = np.random.default_rng(12)
    x = rng.integers(0, 2, size=(60, 6)).astype(float)
    x = np.column_stack([x, np.ones(60), np.r_[1, np.zeros(59)]])
    y = x[:, :6] @ np.array([3.0, -2.0, 1.0, 0.5, 0.25, 0.125]) + rng.normal(
        0, 0.005, size=60
    )
    groups = [f"g{i//2}" for i in range(60)]
    folds = grouped_folds(groups)
    result = cross_validate(x, y, groups, folds)
    assert result["metrics"]["spearman"] > 0.95
    assert result["metrics"]["mae"] < 0.3
    assert len(result["predictions"]) == 60 and len(result["folds"]) == 5
    for fold in result["folds"]:
        assert fold["model"]["active"][-2:] == [False, False]
        train = folds[fold["fold"]]["train"]
        assert fold["model"]["mean"] == pytest.approx(x[train].mean(axis=0))


def test_association_uncertainty_and_pca_are_utility_blind():
    rng = np.random.default_rng(23)
    x = rng.integers(0, 2, size=(60, 4)).astype(float)
    y = x[:, 0] * 2 + rng.normal(0, 0.05, size=60)
    groups = [str(i) for i in range(60)]
    a = associations(x, y, groups, ["signal", "b", "c", "d"], resamples=99)
    signal = next(r for r in a if r["family_id"] == "signal")
    assert signal["spearman"] > 0.8 and signal["p_value"] <= 0.02
    assert len(signal["ci_95"]) == 2
    projection = pca(x, ["a", "b", "c", "d"])
    assert projection == pca(x.copy(), ["a", "b", "c", "d"])
    assert np.array(projection["scores"]).shape == (60, 2)
    assert len(projection["loadings"]) == 2
    assert pca(np.ones((60, 3)), ["a", "b", "c"])["status"] == "unavailable"
