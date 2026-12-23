"""Testing for the quantile forest module (quantile_forest._quantile_forest)."""

import itertools
import math
import pickle
import random
import warnings
from typing import Any

import joblib
import numpy as np
import pytest
from scipy import sparse
from scipy.stats import percentileofscore
from sklearn import datasets
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.ensemble._forest import _generate_sample_indices
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.utils import get_tags
from sklearn.utils._testing import (
    assert_allclose,
    assert_almost_equal,
    assert_array_almost_equal,
    assert_array_equal,
)
from sklearn.utils.estimator_checks import check_sample_weights_not_an_array
from sklearn.utils.validation import check_is_fitted

from quantile_forest import ExtraTreesQuantileRegressor, RandomForestQuantileRegressor
from quantile_forest._quantile_forest import _hash_X, _nanquantile_rows
from quantile_forest._quantile_forest_fast import (
    calc_mean,
    calc_quantile,
    calc_quantile_rank,
    calc_weighted_mean,
    calc_weighted_quantile,
    calc_weighted_quantile_rank,
)

np.random.seed(0)

FOREST_REGRESSORS: dict[str, Any] = {
    "ExtraTreesQuantileRegressor": ExtraTreesQuantileRegressor,
    "RandomForestQuantileRegressor": RandomForestQuantileRegressor,
}

INVERTED_CDF_INTERPOLATIONS = ["inverted_cdf", "averaged_inverted_cdf"]
INTERPOLATIONS = ["linear", "lower", "higher", "midpoint", "nearest"] + INVERTED_CDF_INTERPOLATIONS


def get_unsampled_indices(est, estimator):
    """Return the training indices left out of the bootstrap sample of a tree."""
    return np.flatnonzero(est._get_unsampled_mask(estimator))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, 3, None])
def test_fit_preserves_python_random_state(name, max_samples_leaf):
    """Leaf subsampling must not reseed the caller's Python random generator."""
    original_state = random.getstate()
    try:
        random.seed(42)
        expected_state = random.getstate()
        X = np.arange(40, dtype=float).reshape(20, 2)
        y = np.arange(20, dtype=float)
        FOREST_REGRESSORS[name](
            n_estimators=3,
            max_depth=1,
            max_samples_leaf=max_samples_leaf,
            random_state=0,
        ).fit(X, y)
        assert random.getstate() == expected_state
    finally:
        random.setstate(original_state)


def test_leaf_subsampling_keeps_seeded_selection():
    """Use the same seeded shuffle while keeping the caller's state intact."""
    indices = list(range(10))
    random.Random(17).shuffle(indices)
    expected = np.asarray(indices[:3]) + 1
    original_state = random.getstate()
    try:
        leaf_counts, y_train_indices = RandomForestQuantileRegressor._get_y_train_leaves_slice(
            bootstrap_indices=np.arange(1, 11).reshape(-1, 1),
            X_leaves_bootstrap=np.ones(10, dtype=np.intp),
            sample_weight=None,
            leaf_subsample=True,
            max_node_count=2,
            max_samples_leaf=3,
            random_state=17,
        )
        assert_array_equal(leaf_counts, [0, 3])
        assert_array_equal(y_train_indices[0], expected)
        assert random.getstate() == original_state
    finally:
        random.setstate(original_state)


def check_regression_toy(name, weighted_quantile):
    """Check quantile regression on a toy dataset."""
    quantiles = [0.25, 0.5, 0.75]

    # Toy sample.
    X = [[-2, -2], [-2, -2], [-1, -1], [-1, -1], [1, 1], [1, 2]]
    y = [-1, -1, 0, 1, 1, 2]
    y_test = [[-1, -1], [2, 2], [3, 2]]

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=10, max_samples_leaf=None, bootstrap=False, random_state=0)
    est.fit(X, y, sample_weight=np.ones(len(X)))

    # Check model and apply outputs shape.
    leaf_indices = est.apply(X)
    assert leaf_indices.shape == (len(X), est.n_estimators)
    assert 10 == len(est)

    # Check aggregated quantile predictions.
    y_true = [[0.0, 0.5, 1.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
    y_pred = est.predict(
        y_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=True,
    )
    assert_allclose(y_pred, y_true)

    # Check unaggregated quantile predictions. Each tree's leaf for the first
    # test sample holds the targets 0 and 1, so each tree's quantiles are 0,
    # 0.5, and 1, or 0.25, 0.5, and 0.75 with linear interpolation.
    y_true = [[0.0, 0.5, 1.0], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
    y_pred = est.predict(
        y_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=False,
    )
    assert_allclose(y_pred, y_true)

    y_true = [[0.25, 0.5, 0.75], [2.0, 2.0, 2.0], [2.0, 2.0, 2.0]]
    y_pred = est.predict(
        y_test,
        quantiles=quantiles,
        interpolation="linear",
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=False,
    )
    assert_allclose(y_pred, y_true)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("weighted_quantile", [True, False])
def test_regression_toy(name, weighted_quantile):
    check_regression_toy(name, weighted_quantile)


def check_regression_params(name):
    """Check quantile regression model parameters."""
    params = {
        "criterion": "squared_error",
        "max_depth": 2,
        "min_samples_split": 2,
        "min_samples_leaf": 1,
        "min_weight_fraction_leaf": 0.0,
        "max_features": 1.0,
        "max_leaf_nodes": 16,
        "min_impurity_decrease": 0.0,
        "ccp_alpha": 0.0,
        "monotonic_cst": [0, 1, -1, 0],
    }

    ForestRegressor = FOREST_REGRESSORS[name]

    X, y = datasets.make_regression(n_features=4, n_informative=2, shuffle=True, random_state=0)

    est = ForestRegressor(**params, random_state=0).fit(X, y)

    for param in params:
        assert getattr(est, param) == getattr(est.estimators_[0], param)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_regression_params(name):
    check_regression_params(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_criterion_friedman_mse(name):
    """Check that "friedman_mse" is replaced with "squared_error", as in scikit-learn.

    Scikit-learn 1.9 deprecated the criterion, and its forests still accept it
    (with a warning) when they are initialized.
    """
    X, y = datasets.make_regression(n_samples=100, n_features=4, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    with pytest.warns(FutureWarning, match="friedman_mse"):
        est = ForestRegressor(n_estimators=5, criterion="friedman_mse", random_state=0)
    assert est.criterion == "squared_error"

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no more warnings
        est.fit(X, y)
        expected = ForestRegressor(n_estimators=5, criterion="squared_error", random_state=0)
        expected.fit(X, y)
    assert_array_equal(est.predict(X), expected.predict(X))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("weighted_leaves", [False, True])
@pytest.mark.parametrize("aggregate_leaves_first", [True, False])
def test_predict_weighted_rows_independent(name, weighted_leaves, aggregate_leaves_first):
    """Check that the weighted prediction of a sample doesn't depend on other samples."""
    X, y = datasets.make_regression(n_samples=200, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, max_samples_leaf=None, bootstrap=True, random_state=0)
    est.fit(X, y)

    kwargs = {
        "weighted_quantile": True,
        "weighted_leaves": weighted_leaves,
        "aggregate_leaves_first": aggregate_leaves_first,
    }
    for quantiles in [[0.25, 0.5, 0.75], "mean"]:
        y_pred = est.predict(X[:20], quantiles, **kwargs)
        for i in range(20):
            assert_array_equal(est.predict(X[[i]], quantiles, **kwargs)[0], y_pred[i])
        assert_array_equal(est.predict(X[19::-1], quantiles, **kwargs), y_pred[::-1])

    proximities = est.proximity_counts(X[:20])
    for i in range(20):
        assert est.proximity_counts(X[[i]]) == proximities[i : i + 1]


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
@pytest.mark.parametrize("weighted", [False, True])
def test_predict_weighted_leaves_per_tree(name, interpolation, weighted):
    """Check that leaf weights do nothing unless leaves are aggregated across trees.

    The samples of a leaf all have the same leaf weight, so the weights can
    only change predictions that aggregate the leaves of different trees.
    """
    X, y = datasets.make_regression(n_samples=200, n_features=2, noise=10, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    # Trees that differ, with leaves of several samples and of different sizes.
    # Without bootstrapping, the leaf samples are weighted by their sample
    # weights too.
    sample_weight = np.random.default_rng(0).uniform(0.5, 2, size=len(y)) if weighted else None
    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=None,
        min_samples_leaf=5,
        max_features=1,
        bootstrap=not weighted,
        random_state=0,
    )
    est.fit(X, y, sample_weight=sample_weight)

    for quantiles in [[0.1, 0.5, 0.9], "mean"]:
        kwargs = {"quantiles": quantiles, "interpolation": interpolation}

        # For each tree, the predictions are those without leaf weights.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # some samples have no OOB trees
            for oob_score in [False, True] if est.bootstrap else [False]:
                kwargs_tree = {"aggregate_leaves_first": False, "oob_score": oob_score, **kwargs}
                y_pred = est.predict(X, weighted_leaves=False, **kwargs_tree)
                y_pred_leaves = est.predict(X, weighted_leaves=True, **kwargs_tree)
                assert_array_equal(y_pred_leaves, y_pred)

        # Aggregated across trees, the leaf weights do change predictions.
        y_pred = est.predict(X, weighted_leaves=False, **kwargs)
        y_pred_leaves = est.predict(X, weighted_leaves=True, **kwargs)
        assert np.any(y_pred_leaves != y_pred)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
@pytest.mark.parametrize("weighted", [False, True])
def test_predict_weights_below_one_ends(name, interpolation, weighted):
    """Check that the 0 and 1 quantiles are the smallest and largest leaf samples.

    Leaf weights and sample weights can give leaf samples weights below 1,
    which must not move the ends of the quantiles.
    """
    X, y = datasets.make_regression(n_samples=200, n_features=2, noise=10, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    sample_weight = np.random.default_rng(0).uniform(0.5, 2, size=len(y)) if weighted else None
    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=None,
        min_samples_leaf=5,
        bootstrap=not weighted,
        random_state=0,
    )
    est.fit(X, y, sample_weight=sample_weight)

    for aggregate_leaves_first in [True, False]:
        kwargs = {
            "quantiles": [0.0, 1.0],
            "weighted_leaves": True,
            "aggregate_leaves_first": aggregate_leaves_first,
        }

        # The inverted CDF gives the smallest and largest samples (of positive
        # weight) at q=0 and q=1.
        expected = est.predict(X, interpolation="inverted_cdf", **kwargs)
        assert_allclose(est.predict(X, interpolation=interpolation, **kwargs), expected)


def check_predict_quantiles_toy(name):
    """Check quantile predictions on toy data."""
    quantiles = [0.25, 0.5, 0.75]

    ForestRegressor = FOREST_REGRESSORS[name]

    # Check predicted quantiles on toy sample.
    X = [[-2, -2], [-2, -2], [-1, -1], [-1, -1], [1, 1], [1, 2]]
    y = [-1, -1, 0, 1, 1, 2]

    est = ForestRegressor(n_estimators=1, max_samples_leaf=None, bootstrap=False, random_state=0)
    est.fit(X, y)

    expected = [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    y_pred = est.predict(X, quantiles, interpolation="lower")
    assert_array_equal(y_pred, expected)

    expected = [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    y_pred = est.predict(X, quantiles, interpolation="higher")
    assert_array_equal(y_pred, expected)

    expected = [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [0.5, 0.5, 0.5],
        [0.5, 0.5, 0.5],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    y_pred = est.predict(X, quantiles, interpolation="midpoint")
    assert_array_equal(y_pred, expected)

    expected = [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, 1.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    y_pred = est.predict(X, quantiles, interpolation="nearest")
    assert_array_equal(y_pred, expected)

    expected = [
        [-1.0, -1.0, -1.0],
        [-1.0, -1.0, -1.0],
        [0.25, 0.5, 0.75],
        [0.25, 0.5, 0.75],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ]
    y_pred = est.predict(X, quantiles, interpolation="linear")
    assert_array_equal(y_pred, expected)

    for oob_score in [False, True]:
        est = ForestRegressor(
            n_estimators=25,
            max_depth=1,
            max_samples_leaf=None,
            bootstrap=True,
            random_state=0,
        )
        est.fit(X, y)

        # Check that weighted and unweighted quantiles are approximately equal.
        y_pred1 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=True,
            weighted_leaves=False,
            oob_score=oob_score,
        )
        y_pred2 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=False,
            weighted_leaves=False,
            oob_score=oob_score,
        )
        assert_allclose(y_pred1, y_pred2)

        # Check that weighted and unweighted leaves are not equal.
        y_pred1 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=True,
            weighted_leaves=True,
            oob_score=oob_score,
        )
        y_pred2 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=True,
            weighted_leaves=False,
            oob_score=oob_score,
        )
        with pytest.raises(AssertionError):
            assert_allclose(y_pred1, y_pred2)

        # Check that leaf weighting without weighted quantiles does nothing.
        y_pred1 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=False,
            weighted_leaves=True,
            oob_score=oob_score,
        )
        y_pred2 = est.predict(
            X,
            quantiles=quantiles,
            weighted_quantile=False,
            weighted_leaves=False,
            oob_score=oob_score,
        )
        assert_array_equal(y_pred1, y_pred2)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_predict_quantiles_toy(name):
    check_predict_quantiles_toy(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_predict_quantiles_array_like(name, max_samples_leaf):
    """Check that quantiles can be any array-like of floats, or "mean" in a list."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, max_samples_leaf=max_samples_leaf, random_state=0)
    est.fit(X, y)

    quantiles = [0.25, 0.5, 0.75]
    y_pred = est.predict(X, quantiles=quantiles)
    for quantiles_array_like in [
        tuple(quantiles),
        np.array(quantiles),
        np.array(quantiles, dtype=np.float32),
    ]:
        assert_allclose(est.predict(X, quantiles=quantiles_array_like), y_pred)

    for quantile in [np.float32(0.5), np.array(0.5), np.int64(1)]:
        assert_allclose(est.predict(X, quantiles=quantile), est.predict(X, float(quantile)))

    est.set_params(default_quantiles=np.array(quantiles))
    assert_allclose(est.predict(X), y_pred)

    assert_allclose(est.predict(X, quantiles=["mean"]), est.predict(X, quantiles="mean"))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_default_quantiles_invalid(name):
    """Check that invalid default quantiles raise an error when fitting."""
    X, y = datasets.make_regression(n_samples=50, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    for default_quantiles in [2.0, -0.5, "median", [0.5, -1], [], [[0.1, 0.5]]]:
        est = ForestRegressor(n_estimators=2, default_quantiles=default_quantiles)
        with pytest.raises(ValueError):
            est.fit(X, y)
        assert not hasattr(est, "estimators_")  # rejected before fitting the forest

    for default_quantiles in [None, 0.5, [0.1, 0.9], np.array([0.25, 0.75]), "mean"]:
        ForestRegressor(n_estimators=2, default_quantiles=default_quantiles).fit(X, y)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
@pytest.mark.parametrize("weighted_quantile", [True, False])
def test_predict_quantiles_invalid(name, max_samples_leaf, weighted_quantile):
    """Check that invalid quantiles raise an error instead of predicting."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, max_samples_leaf=max_samples_leaf, random_state=0)
    est.fit(X, y)

    for quantiles in [
        np.nan,
        [0.5, np.nan],
        [],
        -0.01,
        1.01,
        "median",
        [0.5, "mean"],
        [[0.5]],
        [0.1, [0.2, 0.3]],  # ragged
    ]:
        with pytest.raises(ValueError, match="Quantiles must"):
            est.predict(X, quantiles=quantiles, weighted_quantile=weighted_quantile)

    # The Cython predictor checks its inputs too.
    X_leaves = est.apply(X)
    for quantiles in [[np.nan], []]:
        with pytest.raises(ValueError, match="Quantiles must"):
            est.forest_.predict(quantiles, X_leaves, weighted_quantile=weighted_quantile)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_predict_options_invalid(name, max_samples_leaf):
    """Check that invalid interpolation methods and kinds of ranks raise clear errors."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, max_samples_leaf=max_samples_leaf, random_state=0)
    est.fit(X, y)

    # Options that are not strings.
    for interpolation in [None, 1, ["linear"]]:
        with pytest.raises(ValueError, match="`interpolation` must be a string"):
            est.predict(X, quantiles=0.5, interpolation=interpolation)
    for kind in [None, 1, ["rank"]]:
        with pytest.raises(ValueError, match="`kind` must be a string"):
            est.quantile_ranks(X, y, kind=kind)

    # Unknown options are named as they were passed.
    with pytest.raises(ValueError, match="'median'"):
        est.predict(X, quantiles=0.5, interpolation="median")
    with pytest.raises(ValueError, match="Invalid kind 'median', which must be one of: rank,"):
        est.quantile_ranks(X, y, kind="median")
    if max_samples_leaf is None:
        expected = "Invalid interpolation method 'median', which must be one of: linear,"
        with pytest.raises(ValueError, match=expected):
            est.predict(X, quantiles=0.5, interpolation="median")

    # Bytes are still accepted.
    assert_array_equal(
        est.predict(X, quantiles=0.5, interpolation=b"linear"),
        est.predict(X, quantiles=0.5, interpolation="linear"),
    )
    assert_array_equal(
        est.quantile_ranks(X, y, kind=b"weak"), est.quantile_ranks(X, y, kind="weak")
    )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_predict_uses_fitted_trees(name, max_samples_leaf):
    """Check that predictions use the fitted trees, even if n_estimators changes."""
    X, y = datasets.make_regression(n_samples=120, n_features=2, random_state=0)
    X_train, y_train, X_test = X[:100], y[:100], X[100:]

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=10, max_samples_leaf=max_samples_leaf, bootstrap=True, random_state=0
    )
    est.fit(X_train, y_train)

    quantiles = [0.1, 0.5, 0.9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some samples have no OOB trees
        y_pred = est.predict(X_test, quantiles=quantiles)
        y_pred_oob = est.predict(X_train, quantiles=quantiles, oob_score=True)

        for n_estimators in [5, 20]:  # e.g., set before a warm-start refit
            est.set_params(n_estimators=n_estimators)
            assert_allclose(est.predict(X_test, quantiles=quantiles), y_pred)
            assert_allclose(est.predict(X_train, quantiles=quantiles, oob_score=True), y_pred_oob)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, 3, None])
def test_predict_uses_fitted_leaves(name, max_samples_leaf):
    """Check that predictions use the fitted leaves, even if max_samples_leaf changes."""
    X, y = datasets.make_regression(n_samples=120, n_features=2, noise=10, random_state=0)
    X_train, y_train, X_test = X[:100], y[:100], X[100:]

    ForestRegressor = FOREST_REGRESSORS[name]

    # Leaves of several samples, so that it matters how many of them each keeps.
    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=max_samples_leaf,
        min_samples_leaf=5,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)

    def predict():
        """Return predictions from leaves aggregated across trees or not, and OOB ones."""
        quantiles = [0.1, 0.5, 0.9]
        return [
            est.predict(X_test, quantiles=quantiles),
            est.predict(X_test, quantiles=quantiles, aggregate_leaves_first=False),
            est.predict(X_train, quantiles=quantiles, oob_score=True),
        ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some samples have no OOB trees
        expected = predict()

        for changed in [1, 3, None]:  # e.g., set before a warm-start refit
            est.set_params(max_samples_leaf=changed)
            for actual_pred, expected_pred in zip(predict(), expected):
                assert_array_equal(actual_pred, expected_pred)

        # Forests fit by version 1.5.0 or earlier did not record how many samples
        # their leaves keep, so their predictions go by the parameter.
        est.set_params(max_samples_leaf=max_samples_leaf)
        del est._single_sample_leaves
        for actual_pred, expected_pred in zip(predict(), expected):
            assert_array_equal(actual_pred, expected_pred)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("monotonic_cst, changed", [([1, -1], None), (None, [1, -1])])
def test_predict_uses_fitted_leaf_bounds(name, monotonic_cst, changed):
    """Check that the methods use the fitted leaf bounds, even if monotonic_cst changes."""
    X, y = datasets.make_regression(n_samples=120, n_features=2, noise=10, random_state=0)
    X_train, y_train, X_test, y_test = X[:100], y[:100], X[100:], y[100:]

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=10, monotonic_cst=monotonic_cst, bootstrap=True, random_state=0
    )
    est.fit(X_train, y_train)

    def predict_and_rank():
        """Return predictions and quantile ranks, and OOB ones."""
        quantiles = [0.1, 0.5, 0.9]
        return [
            est.predict(X_test, quantiles=quantiles),
            est.predict(X_train, quantiles=quantiles, oob_score=True),
            est.quantile_ranks(X_test, y_test),
            est.quantile_ranks(X_train, y_train, oob_score=True),
        ]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some samples have no OOB trees
        expected = predict_and_rank()

        # The leaves are clipped to their bounds if the forest was fit with
        # constraints, which need one sample per leaf, whatever is set after
        # (e.g., before a warm-start refit).
        for params in [{"monotonic_cst": changed}, {"max_samples_leaf": None}]:
            est.set_params(**params)
            for actual, expected_output in zip(predict_and_rank(), expected):
                assert_array_equal(actual, expected_output)


def check_predict_quantiles(
    name,
    max_samples,
    max_samples_leaf,
    quantiles,
    weighted_quantile,
    aggregate_leaves_first,
):
    """Check quantile predictions."""
    ForestRegressor = FOREST_REGRESSORS[name]

    # Check predicted quantiles on (semi-)random data.
    x1 = np.random.choice(np.arange(0, 101), size=1000)
    e1_high = 10
    e1 = np.random.uniform(0, e1_high)

    X_train = x1.reshape(-1, 1)
    y_train = np.squeeze(x1 * 2 + e1)

    x2 = np.random.choice(np.arange(0, 101), size=4)

    X_test = x2.reshape(-1, 1)
    y_test = np.squeeze(X_test * 2)

    y_train = y_train.astype(np.float64)
    y_test = y_test.astype(np.float64)

    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
    )
    if isinstance(quantiles, list):
        assert y_pred.shape == (X_test.shape[0], len(quantiles))
        assert_array_almost_equal(y_pred[:, 1], y_test, -e1_high)
    else:
        assert y_pred.shape == (X_test.shape[0],)
        assert_array_almost_equal(y_pred, y_test, -e1_high)

    # Check predicted quantiles on regression dataset.
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=0)

    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
    )
    if isinstance(quantiles, list):
        assert y_pred.shape == (X_test.shape[0], len(quantiles))
    else:
        assert y_pred.shape == (X_test.shape[0],)

    if isinstance(quantiles, list):
        # Check that predicted values are monotonic.
        assert np.all(np.less_equal(y_pred[:, 0], y_pred[:, 1]))
        assert np.all(np.less_equal(y_pred[:, 1], y_pred[:, 2]))

    # Check that weighted and unweighted quantiles are all equal.
    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred_1 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=True,
        weighted_leaves=False,
        aggregate_leaves_first=aggregate_leaves_first,
    )
    y_pred_2 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=False,
        weighted_leaves=False,
        aggregate_leaves_first=aggregate_leaves_first,
    )
    assert_allclose(y_pred_1, y_pred_2)

    # Check that weighted and unweighted leaves are all equal.
    est = ForestRegressor(
        n_estimators=1,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred_1 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        weighted_leaves=True,
        aggregate_leaves_first=False,
    )
    y_pred_2 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        weighted_leaves=False,
        aggregate_leaves_first=False,
    )
    assert_allclose(y_pred_1, y_pred_2)

    # Check that aggregated and unaggregated quantiles are all equal.
    est = ForestRegressor(
        n_estimators=1,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred_1 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        weighted_leaves=False,
        aggregate_leaves_first=True,
    )
    y_pred_2 = est.predict(
        X_test,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        weighted_leaves=False,
        aggregate_leaves_first=False,
    )
    assert_allclose(y_pred_1, y_pred_2)

    # Check that omitting quantiles is the same as setting to 0.5.
    est = ForestRegressor(
        n_estimators=1,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred_1 = est.predict(
        X_test,
        weighted_quantile=weighted_quantile,
        weighted_leaves=False,
        aggregate_leaves_first=True,
    )
    y_pred_2 = est.predict(
        X_test,
        quantiles=0.5,
        weighted_quantile=weighted_quantile,
        weighted_leaves=False,
        aggregate_leaves_first=False,
    )
    assert_allclose(y_pred_1, y_pred_2)

    # Check that unaggregated predicted means match non-quantile regressor.
    if not aggregate_leaves_first:
        if name == "ExtraTreesQuantileRegressor":
            est1 = ExtraTreesRegressor(
                n_estimators=1 if max_samples_leaf == 1 else 10,
                random_state=0,
            )
        else:
            est1 = RandomForestRegressor(
                n_estimators=1 if max_samples_leaf == 1 else 10,
                random_state=0,
            )
        est2 = ForestRegressor(
            n_estimators=1 if max_samples_leaf == 1 else 10,
            default_quantiles=None,
            max_samples_leaf=max_samples_leaf,
            random_state=0,
        )
        y_pred_1 = est1.fit(X_train, y_train).predict(X_test)
        y_pred_2 = est2.fit(X_train, y_train).predict(
            X_test,
            quantiles=None,
            weighted_quantile=weighted_quantile,
            weighted_leaves=False,
            aggregate_leaves_first=False,
        )
        assert_allclose(y_pred_1, y_pred_2)

        # Check multi-target outputs.
        X = np.linspace(-1, 0.3, 500)
        y = np.empty((len(X), 2))
        y[:, 0] = (X**3) + 3 * np.exp(-6 * (X - 0.3) ** 2)
        y[:, 0] += np.random.normal(0, 0.2 * np.abs(X), len(X))
        y[:, 1] = np.log1p(X + 1)
        y[:, 1] += np.log1p(X + 1) * np.random.uniform(size=len(X))

        est = ForestRegressor(
            n_estimators=1,
            max_samples_leaf=max_samples_leaf,
            max_samples=max_samples,
            bootstrap=True,
            random_state=0,
        )
        est.fit(X.reshape(-1, 1), y)
        y_pred = est.predict(
            X.reshape(-1, 1),
            quantiles=quantiles,
            weighted_quantile=weighted_quantile,
            aggregate_leaves_first=aggregate_leaves_first,
        )
        score = est.score(X.reshape(-1, 1), y, quantiles=0.5)
        assert y_pred.ndim == (3 if isinstance(quantiles, list) else 2)
        assert y_pred.shape[1] == y.shape[1]
        assert np.any(y_pred[:, 0, ...] != y_pred[:, 1, ...])
        assert score > 0.95

        # Check unaggregated predictions with absolute error criterion.
        if quantiles == 0.5:
            X_train_mae = np.array([[1], [1], [3], [1]])
            y_train_mae = np.arange(4)

            X_test_mae = np.array([[5], [4], [2], [0]])

            params = {"criterion": "absolute_error", "max_depth": 1, "random_state": 0}

            if name == "ExtraTreesQuantileRegressor":
                est1 = ExtraTreesRegressor(**params)
            else:
                est1 = RandomForestRegressor(**params)
            est2 = ForestRegressor(max_samples_leaf=None, **params)

            est1.fit(X_train_mae, y_train_mae)
            est2.fit(X_train_mae, y_train_mae)

            y_pred1 = est1.predict(X_test_mae)
            y_pred2 = est2.predict(X_test_mae, quantiles=0.5, aggregate_leaves_first=False)
            assert_allclose(y_pred1, y_pred2)

    # Check that specifying `quantiles` overwrites `default_quantiles`.
    est1 = ForestRegressor(
        n_estimators=1,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est1.fit(X_train, y_train)
    y_pred_1 = est1.predict(X_test, quantiles=0.5)
    est2 = ForestRegressor(
        n_estimators=1,
        default_quantiles=[0.25, 0.5, 0.75],
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est2.fit(X_train, y_train)
    y_pred_2 = est2.predict(X_test, quantiles=0.5)
    assert_allclose(y_pred_1, y_pred_2)

    # Check that specifying `interpolation` changes outputs.
    est = ForestRegressor(
        n_estimators=10,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        random_state=0,
    )
    est.fit(X_train, y_train)
    y_pred_1 = est.predict(X_test, quantiles=0.5, interpolation="linear")
    y_pred_2 = est.predict(X_test, quantiles=0.5, interpolation="nearest")
    assert np.any(y_pred_1 != y_pred_2)

    # Check error if invalid quantiles.
    with pytest.raises(ValueError):
        est.predict(X_test, -0.01)
    with pytest.raises(ValueError):
        est.predict(X_test, 1.01)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples", [None, 0.5, 1.0, 100])
@pytest.mark.parametrize("max_samples_leaf", [None, 1])
@pytest.mark.parametrize("quantiles", [None, "mean", 0.5, [0.2, 0.5, 0.8]])
@pytest.mark.parametrize("weighted_quantile", [True, False])
@pytest.mark.parametrize("aggregate_leaves_first", [True, False])
def test_predict_quantiles(
    name,
    max_samples,
    max_samples_leaf,
    quantiles,
    weighted_quantile,
    aggregate_leaves_first,
):
    check_predict_quantiles(
        name,
        max_samples,
        max_samples_leaf,
        quantiles,
        weighted_quantile,
        aggregate_leaves_first,
    )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
@pytest.mark.parametrize("sparse_container", [sparse.csr_matrix, sparse.csc_matrix])
def test_predict_sparse(name, max_samples_leaf, sparse_container):
    """Check that sparse inputs give the same predictions as dense inputs."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)
    X[X < 0.5] = 0
    X_sparse = sparse_container(X)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=10, max_samples_leaf=max_samples_leaf, bootstrap=True, random_state=0
    )
    est.fit(X_sparse, y)

    for quantiles in [[0.1, 0.5, 0.9], "mean"]:
        assert_allclose(est.predict(X_sparse, quantiles), est.predict(X, quantiles))
    assert_allclose(est.score(X_sparse, y), est.score(X, y))

    # OOB predictions on the sparse training data don't warn that the data differ.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        y_pred_oob = est.predict(X_sparse, quantiles=0.5, oob_score=True)
    assert not any("not identical" in str(w.message) for w in record)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # dense X is not in the training format
        assert_allclose(y_pred_oob, est.predict(X, quantiles=0.5, oob_score=True))


def test_hash_X_sparse():
    """Check that sparse inputs hash equally if they hold the same matrix."""
    X = np.array([[0, 1.5, 0], [2, 0, 0], [0, 0.5, 3]], dtype=np.float32)
    X_csc = sparse.csc_matrix(X)

    # The same matrix, with unsorted indices in column 1 and a duplicate entry in column 2.
    data = np.array([2, 0.5, 1.5, 1, 2], dtype=np.float32)
    indices = np.array([1, 2, 0, 2, 2], dtype=np.int32)
    indptr = np.array([0, 1, 3, 5], dtype=np.int32)
    X_noncanonical = sparse.csc_matrix((data, indices, indptr), shape=X.shape)
    assert not X_noncanonical.has_canonical_format
    assert_array_equal(X_noncanonical.toarray(), X)

    for X_same in [X_noncanonical, X_csc.tocsr()]:
        assert _hash_X(X_same) == _hash_X(X_csc)
    assert _hash_X(sparse.csc_matrix(2 * X)) != _hash_X(X_csc)

    # Hashing does not modify the input.
    assert_array_equal(X_noncanonical.indices, [1, 2, 0, 2, 2])
    assert_array_equal(X_noncanonical.data, [2, 0.5, 1.5, 1, 2])


def test_hash_X_memory_layout(monkeypatch):
    """Check that dense inputs hash equally whatever their memory layout."""
    X = np.random.default_rng(0).normal(size=(100, 3)).astype(np.float32)

    # The same values stored column by column (like those of a pandas
    # DataFrame), and in every other column or row of a larger array.
    X_fortran = np.asfortranarray(X)
    X_columns = np.repeat(X, 2, axis=1)[:, ::2]
    X_rows = np.repeat(X, 2, axis=0)[::2]
    for X_same in [X_fortran, X_columns, X_rows]:
        assert not X_same.flags.c_contiguous
        assert_array_equal(X_same, X)
        assert _hash_X(X_same) == _hash_X(X)

    for X_other in [2 * X, X[::-1], X.reshape(150, 2), X.astype(np.float64)]:
        assert _hash_X(X_other) != _hash_X(X)

    # The hash does not depend on the number of rows that are hashed at a time.
    X_hash = _hash_X(X)
    monkeypatch.setattr("quantile_forest._quantile_forest._HASH_BLOCK_BYTES", 7 * X[:1].nbytes)
    assert _hash_X(X) == _hash_X(X_fortran) == X_hash


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_oob_samples_memory_layout(name):
    """Check that the training samples are recognized in any memory layout."""
    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)
    X_fortran = np.asfortranarray(X)

    ForestRegressor = FOREST_REGRESSORS[name]

    def warns_not_identical(est, X):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            est.predict(X, oob_score=True)
        return any("not identical" in str(w.message) for w in record)

    for X_train, X_oob in [(X, X_fortran), (X_fortran, X)]:
        est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0).fit(X_train, y)
        assert not warns_not_identical(est, X_train)
        assert not warns_not_identical(est, X_oob)
        assert warns_not_identical(est, X_oob + 1)

    # A model fit by an earlier version, which hashed the training samples as
    # they were laid out in memory, still recognizes them in that layout.
    est.X_train_hash_ = joblib.hash(X_fortran.astype(np.float32))
    assert not warns_not_identical(est, X_fortran)
    assert warns_not_identical(est, X)


def check_quantile_ranks_toy(name):
    """Check quantile ranks on toy data."""
    ForestRegressor = FOREST_REGRESSORS[name]

    # Check predicted ranks on toy sample.
    X = [[-2, -2], [-2, -2], [-1, -1], [-1, -1], [1, 1], [1, 2]]
    y = [-1, -1, 0, 1, 1, 2]

    est = ForestRegressor(n_estimators=1, max_samples_leaf=None, bootstrap=False, random_state=0)
    est.fit(X, y)

    expected = [0.75, 0.75, 0.5, 1.0, 1.0, 1.0]
    y_ranks = est.quantile_ranks(X, y, kind="rank")
    assert_array_equal(y_ranks, expected)

    expected = [1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
    y_ranks = est.quantile_ranks(X, y, kind="weak")
    assert_array_equal(y_ranks, expected)

    expected = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    y_ranks = est.quantile_ranks(X, y, kind="strict")
    assert_array_equal(y_ranks, expected)

    expected = [0.5, 0.5, 0.25, 0.75, 0.5, 0.5]
    y_ranks = est.quantile_ranks(X, y, kind="mean")
    assert_array_equal(y_ranks, expected)

    # Check aggregated and unaggregated predicted ranks.
    est = ForestRegressor(n_estimators=2, max_samples_leaf=None, bootstrap=False, random_state=0)
    est.fit(X, y)

    kwargs = {"aggregate_leaves_first": True}

    expected = [0.625, 0.625, 0.375, 0.875, 0.75, 0.75]
    y_ranks = est.quantile_ranks(X, y, kind="rank", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
    y_ranks = est.quantile_ranks(X, y, kind="weak", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    y_ranks = est.quantile_ranks(X, y, kind="strict", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [0.5, 0.5, 0.25, 0.75, 0.5, 0.5]
    y_ranks = est.quantile_ranks(X, y, kind="mean", **kwargs)
    assert_allclose(y_ranks, expected)

    kwargs = {"aggregate_leaves_first": False}

    expected = [0.75, 0.75, 0.5, 1.0, 1.0, 1.0]
    y_ranks = est.quantile_ranks(X, y, kind="rank", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [1.0, 1.0, 0.5, 1.0, 1.0, 1.0]
    y_ranks = est.quantile_ranks(X, y, kind="weak", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [0.0, 0.0, 0.0, 0.5, 0.0, 0.0]
    y_ranks = est.quantile_ranks(X, y, kind="strict", **kwargs)
    assert_allclose(y_ranks, expected)

    expected = [0.5, 0.5, 0.25, 0.75, 0.5, 0.5]
    y_ranks = est.quantile_ranks(X, y, kind="mean", **kwargs)
    assert_allclose(y_ranks, expected)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_quantile_ranks_toy(name):
    check_quantile_ranks_toy(name)


def check_quantile_ranks(name):
    """Check quantile ranks."""
    ForestRegressor = FOREST_REGRESSORS[name]

    # Check predicted ranks on (semi-)random data.
    x1 = np.random.choice(np.arange(0, 101), size=1000)
    e1_high = 10
    e1 = np.random.uniform(0, e1_high)

    X_train = x1.reshape(-1, 1)
    y_train = np.squeeze(x1 * 2 + e1)

    x2 = np.random.choice(np.arange(0, 101), size=10)

    X_test = x2.reshape(-1, 1)
    y_test = np.squeeze(X_test * 2 + e1)

    est = ForestRegressor(n_estimators=10, random_state=0)

    est.fit(X_train, y_train)
    y_ranks = est.quantile_ranks(X_test, y_test)

    assert y_ranks.shape == (X_test.shape[0],)
    assert np.all(y_ranks >= 0)
    assert np.all(y_ranks <= 1)

    # Check predicted ranks on multi-target data.
    y_train = np.stack([np.squeeze(x1), np.squeeze(x1 * 2)], axis=1)
    y_test = np.stack([np.squeeze(X_test - e1), np.squeeze(X_test * 2 + e1)], axis=1)

    est.fit(X_train, y_train)
    y_ranks = est.quantile_ranks(X_test, y_test)

    assert y_ranks.shape == (X_test.shape[0], 2)
    assert np.all(y_ranks >= 0)
    assert np.all(y_ranks <= 1)
    assert np.all(y_ranks[:, 0] < y_ranks[:, 1])

    # Check error if training and test number of targets are not equal.
    est.fit(X_train, y_train[:, 0])  # training target size = 1
    with pytest.raises(ValueError):
        est.quantile_ranks(X_test, y_test[:, :2])  # test target size = 2


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_quantile_ranks(name):
    check_quantile_ranks(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_quantile_ranks_keeps_fitted_features(name):
    """Check that quantile ranks do not reset the fitted feature attributes."""
    pd = pytest.importorskip("pandas")

    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)
    X_df = pd.DataFrame(X, columns=["a", "b", "c"])

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, random_state=0).fit(X_df, y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # X without feature names

        # Scoring a NumPy array keeps the feature names seen during fit.
        est.quantile_ranks(X, y)
        assert_array_equal(est.feature_names_in_, ["a", "b", "c"])

        # Scoring the wrong number of features raises without changing the model.
        with pytest.raises(ValueError):
            est.quantile_ranks(np.hstack([X, X]), y)
        assert est.n_features_in_ == 3

    est.predict(X_df)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_quantile_ranks_monotonic_constraints(name):
    """Check that quantile ranks use the clipped leaf values that predict uses."""
    rng = np.random.RandomState(0)
    X = rng.uniform(0, 10, size=(200, 2))
    y = X[:, 0] + rng.normal(size=200)

    ForestRegressor = FOREST_REGRESSORS[name]

    n_estimators = 25
    est = ForestRegressor(
        n_estimators=n_estimators,
        min_samples_leaf=5,
        monotonic_cst=[1, 0],
        random_state=0,
    )
    est.fit(X, y)

    # With "nearest" interpolation, these quantiles are the clipped leaf values.
    quantiles = np.linspace(0, 1, n_estimators)
    leaf_vals = est.predict(X, quantiles=quantiles, interpolation="nearest")

    # Check ranks of scores between and equal to the clipped leaf values.
    for y_score in [y, leaf_vals[:, 5], leaf_vals[:, 20]]:
        for kind in ["rank", "weak", "strict", "mean"]:
            y_ranks = est.quantile_ranks(X, y_score, kind=kind)
            expected = [
                percentileofscore(v, s, kind=kind) / 100 for v, s in zip(leaf_vals, y_score)
            ]
            assert_allclose(y_ranks, expected)

    # Check ranks calculated for each tree and then averaged.
    for kind in ["rank", "weak", "strict", "mean"]:
        y_ranks = est.quantile_ranks(X[:20], y[:20], kind=kind, aggregate_leaves_first=False)
        expected = [
            np.mean([percentileofscore([v_i], s, kind=kind) / 100 for v_i in v])
            for v, s in zip(leaf_vals[:20], y[:20])
        ]
        assert_allclose(y_ranks, expected)

    # Check OOB ranks of the smallest and largest OOB predictions.
    est.set_params(n_estimators=50, bootstrap=True).fit(X, y)  # so all samples are OOB
    y_min = est.predict(X, quantiles=0, oob_score=True)
    y_max = est.predict(X, quantiles=1, oob_score=True)
    assert_array_equal(est.quantile_ranks(X, y_min, kind="strict", oob_score=True), 0)
    assert_array_equal(est.quantile_ranks(X, y_max, kind="weak", oob_score=True), 1)

    # Check errors for an invalid kind or number of outputs.
    with pytest.raises(ValueError, match="Invalid kind"):
        est.quantile_ranks(X, y, kind="invalid")
    with pytest.raises(ValueError, match="Number of target outputs"):
        est.quantile_ranks(X, np.stack([y, y], axis=1))


def check_proximity_counts(name):
    """Check proximity counts."""
    ForestRegressor = FOREST_REGRESSORS[name]

    # Check proximity counts on toy sample.
    X = [[-2, -2], [-2, -2], [-1, -1], [-1, -1], [1, 1], [1, 2]]
    y = [-1, -1, 0, 1, 1, 2]

    # Check that proximity counts match expected counts without bootstrap.
    est = ForestRegressor(n_estimators=5, max_samples_leaf=None, bootstrap=False, random_state=0)
    est.fit(X, y)

    expected = [
        [(0, 5), (1, 5)],
        [(0, 5), (1, 5)],
        [(2, 5), (3, 5)],
        [(2, 5), (3, 5)],
        [(4, 5)],
        [(5, 5)],
    ]
    proximities = est.proximity_counts(X)
    assert proximities == expected

    # Check proximity counts on shuffled toy sample.
    perm = np.random.permutation(len(y))
    perm_i = np.argsort(perm)
    X = list(np.array(X)[perm])
    y = list(np.array(y)[perm])

    est.fit(X, y)

    expected = [sorted((perm_i[k], v) for k, v in expected[p]) for p in perm]
    proximities = est.proximity_counts(X)
    assert_array_equal(np.array(proximities, dtype=object), np.array(expected, dtype=object))

    # Check proximity counts with `max_proximities` greater than `n_samples`.
    proximities = est.proximity_counts(X, max_proximities=10)
    assert_array_equal([len(p) for p in proximities], [len(e) for e in expected])

    # Check proximity counts with fixed `max_proximities` equal to 1.
    expected = [[e[0]] for e in expected]
    proximities = est.proximity_counts(X, max_proximities=1)
    assert_array_equal([len(p) for p in proximities], [len(e) for e in expected])

    # Check error if `max_proximities` < 1.
    with pytest.raises(ValueError):
        est.proximity_counts(X, max_proximities=0)

    # Check error if `max_proximities` is a float.
    with pytest.raises(ValueError):
        est.proximity_counts(X, max_proximities=1.5)

    # Check that proximity counts match expected counts without splits.
    est = ForestRegressor(
        n_estimators=1,
        max_samples_leaf=None,
        min_samples_leaf=len(X),
        bootstrap=False,
        random_state=0,
    )
    est.fit(X, y)
    proximities = est.proximity_counts(X)
    proximity_counts = [[count for (_, count) in row] for row in proximities]
    assert np.sum(proximity_counts) == (1 * len(X) * len(X))

    # Check proximity counts on regression dataset.
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)
    est = ForestRegressor(n_estimators=10, max_samples_leaf=None, bootstrap=True, random_state=0)
    est.fit(X, y)

    # Check that proximity counts match bootstrap counts.
    n_samples = len(X)
    proximities = est.proximity_counts(X)
    X_leaves = est.apply(X)
    bootstrap_indices = np.array(
        [
            _generate_sample_indices(e.random_state, n_samples, n_samples, None)
            for e in est.estimators_
        ]
    )
    for train_idx, train_idx_prox in enumerate(proximities):
        for proximity_idx, proximity_count in train_idx_prox:
            bootstrap_count = 0
            pairs = zip(X_leaves[train_idx], X_leaves[proximity_idx])
            for i, (train_leaf_idx, prox_leaf_idx) in enumerate(pairs):
                if train_leaf_idx == prox_leaf_idx:
                    counts = np.sum(bootstrap_indices[i] == proximity_idx)
                    bootstrap_count += counts
            assert proximity_count == bootstrap_count

    # Check that sorting is correctly applied.
    for i in range(len(proximities)):
        for j in range(len(proximities[i]) - 1):
            assert proximities[i][j][1] >= proximities[i][j + 1][1]
    proximities_unsorted = est.proximity_counts(X, return_sorted=False)
    assert proximities != proximities_unsorted


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_proximity_counts(name):
    check_proximity_counts(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_proximity_counts_params(name):
    """Check the accepted types of `max_proximities` and the returned types."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, max_samples_leaf=None, random_state=0)
    est.fit(X, y)

    proximities = est.proximity_counts(X[:5], max_proximities=3)
    assert est.proximity_counts(X[:5], max_proximities=np.int64(3)) == proximities

    for max_proximities in [0, 3.0, "3"]:
        with pytest.raises(ValueError):
            est.proximity_counts(X[:5], max_proximities=max_proximities)

    # Unsorted proximities are lists of tuples too.
    proximities = est.proximity_counts(X[:5], return_sorted=False)
    assert all(isinstance(p, list) for p in proximities)
    assert [sorted(p) for p in proximities] == [sorted(p) for p in est.proximity_counts(X[:5])]


def check_max_samples_leaf(name):
    """Check that the `max_samples_leaf` parameter correctly samples leaves."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    max_leaf_sizes = []
    for max_samples_leaf in [0.99 / len(X), 1, 3.0 / len(X), 5, 20, None]:
        est = ForestRegressor(
            n_estimators=10,
            min_samples_leaf=max_samples_leaf if max_samples_leaf is not None else len(X),
            max_samples_leaf=max_samples_leaf,
            random_state=0,
        )
        est.fit(X, y)

        max_leaf_size = 0
        _, leaf_offsets, _ = est._get_y_train_leaves(X, y[:1])
        for n_leaf_samples in np.diff(leaf_offsets, axis=1).ravel():
            if n_leaf_samples > max_leaf_size:
                max_leaf_size = n_leaf_samples

            # Check that ints and floats correctly sample leaves.
            if isinstance(max_samples_leaf, int):
                assert n_leaf_samples <= max_samples_leaf
            elif isinstance(max_samples_leaf, float):
                max_int = math.ceil(max_samples_leaf * len(X))
                assert n_leaf_samples <= max_int

        max_leaf_sizes.append(max_leaf_size)

    # Check that larger values do not result in smaller maximum leaf sizes.
    for max_1, max_2 in zip(max_leaf_sizes[::], max_leaf_sizes[1::]):
        assert max_1 <= max_2

    # Check error if `max_samples_leaf` <= 0, float larger than 1, or string.
    for max_samples_leaf in [0, 1.5, "None"]:
        for param_validation in [True, False]:
            est = ForestRegressor(n_estimators=1, max_samples_leaf=max_samples_leaf)
            est.param_validation = param_validation
            with pytest.raises(ValueError):
                est.fit(X, y)
            est.max_samples_leaf = max_samples_leaf
            with pytest.raises(ValueError):
                est._get_y_train_leaves(X, y)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_max_samples_leaf(name):
    check_max_samples_leaf(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1.0, 1000])
def test_max_samples_leaf_above_leaf_sizes(name, max_samples_leaf):
    """Check that a limit above every leaf size keeps all samples, like None."""
    X, y = datasets.make_regression(n_samples=300, n_features=3, noise=1.0, random_state=0)
    params = {"n_estimators": 10, "min_samples_leaf": 10, "random_state": 0}

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(max_samples_leaf=max_samples_leaf, **params).fit(X, y)
    est_none = ForestRegressor(max_samples_leaf=None, **params).fit(X, y)

    # The leaves keep all of their samples, as with None.
    for attr in ["tree_offsets", "leaf_offsets", "y_train_indices"]:
        assert_array_equal(
            np.asarray(getattr(est.forest_, attr)), np.asarray(getattr(est_none.forest_, attr))
        )

    # A float of 1.0 means all samples, so it must not use the 1-sample path.
    quantiles = [0.1, 0.5, 0.9]
    for weighted_quantile in [True, False]:
        assert_allclose(
            est.predict(X, quantiles=quantiles, weighted_quantile=weighted_quantile),
            est_none.predict(X, quantiles=quantiles, weighted_quantile=weighted_quantile),
        )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_leaf_samples_memory(name):
    """Check that the leaf samples take memory in proportion to their number."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(1000, 2))
    X[:500] = 0  # samples with the same features share a leaf, however deep the tree
    y = rng.normal(size=len(X))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=False, max_samples_leaf=None, random_state=0)
    est.fit(X, y)

    # Each tree stores each training sample once, as 32-bit integers.
    forest = est.forest_
    tree_offsets = np.asarray(forest.tree_offsets)
    leaf_offsets = np.asarray(forest.leaf_offsets)
    y_train_indices = np.asarray(forest.y_train_indices)
    assert_array_equal(tree_offsets, np.arange(6) * len(X))
    assert_array_equal(leaf_offsets[:, -1], len(X))
    assert y_train_indices.shape == (1, 5 * len(X))
    assert leaf_offsets.dtype == y_train_indices.dtype == np.int32
    nbytes = tree_offsets.nbytes + leaf_offsets.nbytes + y_train_indices.nbytes

    # Padding the samples of each node to those of the largest leaf would take
    # far more memory, and pickles take as little as the forest.
    assert np.asarray(forest.y_train_leaves).nbytes > 100 * nbytes
    assert len(pickle.dumps(forest)) < nbytes + np.asarray(forest.y_train).nbytes + 1000


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_max_samples(name, monkeypatch):
    """Check error if there are too many training samples to store."""
    X, y = datasets.make_regression(n_samples=50, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    monkeypatch.setattr("quantile_forest._quantile_forest._MAX_SAMPLES", 49)
    with pytest.raises(ValueError, match="At most 49 training samples, and bootstrap"):
        ForestRegressor(n_estimators=1).fit(X, y)


@pytest.mark.parametrize("max_samples_leaf", [1, 2, None])
def test_empty_leaf_stays_empty(max_samples_leaf):
    """Check that a leaf whose samples all have zero weight keeps no samples."""
    bootstrap_indices = np.arange(1, 5).reshape(-1, 1)  # one-based, for one output
    X_leaves_bootstrap = np.array([1, 1, 2, 2])
    sample_weight = np.array([[1.0], [1.0], [0.0], [0.0]])

    leaf_counts, y_train_indices = RandomForestQuantileRegressor._get_y_train_leaves_slice(
        bootstrap_indices,
        X_leaves_bootstrap,
        sample_weight,
        leaf_subsample=max_samples_leaf is not None,
        max_node_count=3,
        max_samples_leaf=2 if max_samples_leaf is None else max_samples_leaf,
        random_state=0,
    )

    assert_array_equal(leaf_counts, [0, 1 if max_samples_leaf == 1 else 2, 0])
    assert set(y_train_indices[0]) <= {1, 2}


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("monotonic", [False, True])
def test_empty_leaf_has_no_value(name, monotonic):
    """Check that a tree whose leaf has no samples is left out of predictions."""
    X, y = datasets.make_regression(n_samples=50, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    kwargs = {"monotonic_cst": [1, 0]} if monotonic else {}
    est = ForestRegressor(n_estimators=3, random_state=0, **kwargs).fit(X, y)

    # Empty the leaf that the first sample reaches in the first tree.
    leaves = est.apply(X[:1])[0]
    forest = est.forest_
    y_train_leaves = np.asarray(forest.y_train_leaves)
    y_train_leaves[0, leaves[0]] = 0
    est.forest_ = type(forest)(
        np.asarray(forest.y_train), y_train_leaves, np.asarray(forest.y_bound_leaves)
    )

    # The prediction then comes from the other trees' (clipped) leaf values.
    y_train = np.asarray(est.forest_.y_train)[0]
    y_bound_leaves = np.asarray(est.forest_.y_bound_leaves)
    values = []
    for tree in [1, 2]:
        value = y_train[y_train_leaves[tree, leaves[tree], 0, 0] - 1]
        if monotonic:
            value = np.clip(value, *y_bound_leaves[tree, leaves[tree]])
        values.append(value)

    assert_allclose(est.predict(X[:1], quantiles="mean"), np.mean(values))
    assert_allclose(
        est.predict(X[:1], quantiles=[0.25, 0.75], interpolation="linear")[0],
        np.quantile(values, [0.25, 0.75], method="linear"),
    )
    for score in [min(values) - 1, np.mean(values), max(values) + 1]:
        assert_allclose(
            est.quantile_ranks(X[:1], [score], kind="weak"), np.mean(np.array(values) <= score)
        )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("weighted", [False, True])
def test_empty_leaf_weighted_leaves(name, weighted):
    """Check that an empty leaf is left out of weighted_leaves predictions."""
    X, y = datasets.make_regression(n_samples=50, n_features=2, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.5, 2.0, size=len(y)) if weighted else None

    ForestRegressor = FOREST_REGRESSORS[name]
    est = ForestRegressor(
        n_estimators=3,
        max_samples_leaf=None,
        min_samples_leaf=5,
        bootstrap=not weighted,
        random_state=0,
    ).fit(X, y, sample_weight=sample_weight)

    # Empty the leaf that the first sample reaches in the first tree.
    leaves = est.apply(X[:1])[0]
    forest = est.forest_
    y_train_leaves = np.asarray(forest.y_train_leaves)
    y_train_leaves[0, leaves[0]] = 0
    sw = np.asarray(forest.sample_weight) if weighted else None
    est.forest_ = type(forest)(np.asarray(forest.y_train), y_train_leaves, sample_weight=sw)

    # Compare against the same forest without the empty-leaf tree.
    expected_est = ForestRegressor(
        n_estimators=2,
        max_samples_leaf=None,
        min_samples_leaf=5,
        bootstrap=not weighted,
        random_state=0,
    ).fit(X, y, sample_weight=sample_weight)
    expected_est.estimators_ = est.estimators_[1:]
    expected_est.forest_ = type(forest)(
        np.asarray(forest.y_train), y_train_leaves[1:], sample_weight=sw
    )

    quantiles = [0.1, 0.25, 0.5, 0.75, 0.9]
    for interpolation in INTERPOLATIONS:
        assert_allclose(
            est.predict(
                X[:1], quantiles=quantiles, interpolation=interpolation, weighted_leaves=True
            ),
            expected_est.predict(
                X[:1], quantiles=quantiles, interpolation=interpolation, weighted_leaves=True
            ),
        )
    assert_allclose(
        est.predict(X[:1], quantiles="mean", weighted_leaves=True),
        expected_est.predict(X[:1], quantiles="mean", weighted_leaves=True),
    )


def check_missing_values(name):
    """Check that missing values are supported where the scikit-learn forest supports them."""
    ForestRegressor = FOREST_REGRESSORS[name]
    SklearnForestRegressor = {
        "ExtraTreesQuantileRegressor": ExtraTreesRegressor,
        "RandomForestQuantileRegressor": RandomForestRegressor,
    }[name]

    rng = np.random.default_rng(0)
    X, y = datasets.make_regression(n_samples=500, n_features=4, noise=10.0, random_state=0)
    X[rng.random(X.shape) < 0.2] = np.nan
    X_train, X_test, y_train, y_test = X[:400], X[400:], y[:400], y[400:]
    X_train_complete = np.nan_to_num(X_train)

    params = {"n_estimators": 10, "bootstrap": True, "random_state": 0}
    est = ForestRegressor(max_samples_leaf=None, **params)
    sklearn_est = SklearnForestRegressor(oob_score=True, **params)

    # Check that the estimator tags agree with those of the scikit-learn forest.
    assert get_tags(est).input_tags.allow_nan
    assert get_tags(sklearn_est).input_tags.allow_nan

    est.fit(X_train, y_train)
    sklearn_est.fit(X_train, y_train)

    # Check that the mean predictions match those of the scikit-learn forest, as
    # they do only if samples with missing values reach the same leaves as when
    # the trees were fit.
    kwargs = {"quantiles": "mean", "aggregate_leaves_first": False}
    assert_allclose(est.predict(X_test, **kwargs), sklearn_est.predict(X_test))
    y_pred_oob = est.predict(X_train, oob_score=True, **kwargs)
    has_oob = ~np.isnan(y_pred_oob)  # samples in-bag for every tree have no OOB value
    assert has_oob.mean() > 0.9
    assert_allclose(y_pred_oob[has_oob], sklearn_est.oob_prediction_[has_oob])

    # Check the quantiles, quantile ranks, and proximity counts.
    y_pred = est.predict(X_test, quantiles=[0.1, 0.5, 0.9])
    assert np.all(np.isfinite(y_pred))
    assert np.all(np.diff(y_pred, axis=1) >= 0)
    y_ranks = est.quantile_ranks(X_test, y_test)
    assert np.all((y_ranks >= 0) & (y_ranks <= 1))
    assert len(est.proximity_counts(X_test)) == len(X_test)

    # Check that a forest fit without missing values accepts them when predicting.
    est.fit(X_train_complete, y_train)
    sklearn_est.fit(X_train_complete, y_train)
    assert_allclose(est.predict(X_test, **kwargs), sklearn_est.predict(X_test))

    # Check that missing values are supported with absolute errors too.
    params_criterion = {**params, "n_estimators": 3, "criterion": "absolute_error"}
    est_criterion = ForestRegressor(**params_criterion)
    assert get_tags(est_criterion).input_tags.allow_nan
    assert get_tags(SklearnForestRegressor(**params_criterion)).input_tags.allow_nan
    est_criterion.fit(X_train, y_train)

    # Check that missing values are rejected in sparse inputs and in the targets.
    with pytest.raises(ValueError):
        est.fit(sparse.csr_matrix(X_train), y_train)
    y_train_missing = y_train.copy()
    y_train_missing[0] = np.nan
    with pytest.raises(ValueError):
        est.fit(X_train_complete, y_train_missing)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_missing_values(name):
    check_missing_values(name)


def check_oob_samples(name):
    """Check OOB sample generation."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        _, X_indices = est.fit(X, y)._oob_samples(X)

    assert len(X_indices) == len(y)

    mean_oob_count = X_indices[X_indices == 1].sum() / X_indices.shape[1]
    actual = mean_oob_count / len(y)
    expected = 1.0 / math.e  # OOB count should asymptotically approach 1/e
    assert_almost_equal(actual, expected, decimal=2)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_oob_samples(name):
    check_oob_samples(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_oob_samples_indices_invalid(name, max_samples_leaf):
    """Check that invalid training indices raise an error, instead of predicting NaN."""
    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=20, max_samples_leaf=max_samples_leaf, bootstrap=True, random_state=0
    )
    est.fit(X, y)

    def call_methods(indices):
        # Call the methods that take indices of OOB samples, on as many samples.
        X_oob, y_oob = X[: len(indices)], y[: len(indices)]
        est.proximity_counts(X_oob, oob_score=True, indices=indices)
        y_ranks = est.quantile_ranks(X_oob, y_oob, oob_score=True, indices=indices)
        return est.predict(X_oob, quantiles=0.5, oob_score=True, indices=indices), y_ranks

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # samples without OOB trees

        # Training indices, or -1 for samples that are not training samples, as
        # integers or as floats.
        expected = call_methods(np.array([0, 1, 99, -1, 3]))
        for indices in [[0, 1, 99, -1, 3], np.array([0.0, 1.0, 99.0, -1.0, 3.0])]:
            for actual, expected_values in zip(call_methods(indices), expected):
                assert_array_equal(actual, expected_values)

        # Indices that are not training indices.
        for indices in [[0, 1, 100], [0, 1, -2], [0, 1, 0.5], [0, 1, np.nan], [0, 1, np.inf]]:
            with pytest.raises(ValueError, match="`indices` must be training indices"):
                call_methods(indices)

        # Indices that are not a one-dimensional array of numbers.
        for indices in [[[0], [1], [2]], ["0", "1", "2"], [True, False, True], [0, None, 2]]:
            with pytest.raises(ValueError, match="`indices` must be a one-dimensional"):
                call_methods(indices)


def check_oob_samples_duplicates(name):
    """Check OOB sampling with duplicates."""
    X = np.array(
        [
            [1, 2, 3],
            [4, 5, 6],
            [7, 8, 9],
            [10, 11, 12],
            [13, 14, 15],
            [13, 14, 15],
        ]
    )
    y = np.array([-1, 10, 20, 30, 40, 41], dtype=np.float64)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=1, bootstrap=True, oob_score=True, random_state=0)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        est.fit(X, y)
        _, X_indices1 = est._oob_samples(X, duplicates=None)
        _, X_indices2 = est._oob_samples(X, duplicates=[[4, 5]])
    assert len(X_indices1) == len(y)
    assert len(X_indices2) == len(y)
    assert np.all(X_indices1[:4] == X_indices2[:4])
    assert X_indices2[4] == X_indices2[5]


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_oob_samples_duplicates(name):
    check_oob_samples_duplicates(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("weighted", [False, True])
def test_oob_samples_unsampled_masks(name, weighted):
    """Check that OOB samples come from masks of each tree's unsampled indices."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)
    sample_weight = None
    if weighted:  # the bootstrap samples are drawn by weight
        sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, max_samples=0.7, random_state=0)
    for random_state in [0, 1]:  # check that refitting replaces the masks
        est.set_params(random_state=random_state).fit(X, y, sample_weight=sample_weight)
        masks = np.unpackbits(est._unsampled_masks, axis=1, count=len(X)).astype(bool)
        for mask, sample_indices in zip(masks, est.estimators_samples_):
            expected = np.setdiff1d(np.arange(len(X)), sample_indices)
            assert_array_equal(np.flatnonzero(mask), expected)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        # Check that selected rows match the rows of all training samples.
        _, X_indices = est._oob_samples(X)
        indices = [5, -1, 17, 5]
        _, X_indices_selected = est._oob_samples(X[[5, 0, 17, 5]], indices=indices)
        assert_array_equal(X_indices_selected[[0, 2, 3]], X_indices[[5, 17, 5]])
        assert np.all(X_indices_selected[1] == 1)  # token index (-1) is always unsampled

        # Check that the masks are recomputed if missing, e.g., in older models.
        del est._unsampled_masks
        _, X_indices_recomputed = est._oob_samples(X)
        assert_array_equal(X_indices_recomputed, X_indices)

    # Check that no samples are out-of-bag without bootstrapping, with a warning.
    est = ForestRegressor(n_estimators=5, bootstrap=False, random_state=0).fit(X, y)
    assert est._unsampled_masks is None
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _, X_indices = est._oob_samples(X)
    assert any("only exist if bootstrap=True" in str(w.message) for w in record)
    assert not X_indices.any()


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_oob_samples_older_models(name):
    """Check that the OOB samples of models fit by earlier versions are redrawn."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, max_samples=0.7, random_state=0)
    est.fit(X, y)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # some samples have no OOB trees
        _, X_indices = est._oob_samples(X)
        y_pred = est.predict(X, oob_score=True)

        # Models pickled by version 1.4.1 or earlier store neither the masks nor
        # the sample weights. Forests fit with scikit-learn before 1.9 store no
        # weights for their bootstrap samples, and before 1.4, not their number.
        est_old = pickle.loads(pickle.dumps(est))
        attrs = ["_unsampled_masks", "sample_weight_", "_sample_weight", "_n_samples_bootstrap"]
        for attr in attrs:
            if hasattr(est_old, attr):
                delattr(est_old, attr)
            assert_array_equal(est_old._oob_samples(X)[1], X_indices)
            assert_array_equal(est_old.predict(X, oob_score=True), y_pred)

        # Check that the redrawn samples are those drawn when fit, even if their
        # number would now be computed differently (e.g., by a later version of
        # scikit-learn).
        est_new = pickle.loads(pickle.dumps(est))
        del est_new._unsampled_masks
        est_new.max_samples = 0.5
        assert_array_equal(est_new._oob_samples(X)[1], X_indices)


def check_predict_oob(
    name,
    max_samples,
    max_samples_leaf,
    quantiles,
    weighted_quantile,
    aggregate_leaves_first,
):
    """Check OOB predictions."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=20,
        max_samples_leaf=max_samples_leaf,
        max_samples=max_samples,
        bootstrap=True,
        oob_score=True,
        random_state=0,
    )
    est.fit(X, y)

    n_quantiles = None
    median_idx = None
    if isinstance(quantiles, list):
        n_quantiles = len(quantiles)
        median_idx = quantiles.index(0.5)

    # Check that `R^2` score from OOB predictions is close to `oob_score_`.
    y_pred = est.predict(
        X,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
        oob_score=True,
    )
    y_pred_score = r2_score(y, y_pred[:, median_idx])
    if n_quantiles is not None:
        assert y_pred.shape == (len(X), n_quantiles)
    else:
        assert y_pred.shape == (len(X),)
    if quantiles == "mean" and aggregate_leaves_first is False:
        assert math.isclose(est.oob_score_, y_pred_score)
    else:
        assert abs(est.oob_score_ - y_pred_score) < 0.1

    # Check OOB predictions on chunks of (permuted) indexed samples.
    if n_quantiles is not None:
        y_pred_chunks = np.empty((len(X), n_quantiles))
    else:
        y_pred_chunks = np.empty((len(X),))
    perm = np.random.permutation(len(X))
    for indices in np.split(np.arange(len(X)), range(100, len(X), 100)):
        X_chunk = X[perm[indices]]
        y_pred_chunk = est.predict(
            X_chunk,
            quantiles=quantiles,
            weighted_quantile=weighted_quantile,
            aggregate_leaves_first=aggregate_leaves_first,
            oob_score=True,
            indices=perm[indices],
        )
        y_pred_chunks[indices, ...] = y_pred_chunk
        if n_quantiles is not None:
            assert y_pred_chunk.shape == (len(X_chunk), n_quantiles)
        else:
            assert y_pred_chunk.shape == (len(X_chunk),)
    y_pred_chunks = y_pred_chunks[np.argsort(perm)]

    # Check that chunked OOB predictions equal non-chunked OOB predictions.
    assert np.all(y_pred == y_pred_chunks)

    # Check precomputed unsampled indices for OOB scoring.
    unsampled_indices = [None] * est.n_estimators
    for i, estimator in enumerate(est.estimators_):
        unsampled_indices[i] = get_unsampled_indices(est, estimator)
    est.unsampled_indices_ = unsampled_indices
    y_pred_precomputed_indices = est.predict(
        X,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
        oob_score=True,
    )
    assert np.all(y_pred == y_pred_precomputed_indices)

    # Check single-row OOB scoring.
    y_pred_single_row = est.predict(
        X[:1],
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
        oob_score=True,
        indices=np.zeros(1),
    )
    assert np.all(y_pred[:1] == y_pred_single_row)

    # Check that OOB predictions indexed by -1 return IB predictions.
    y_pred_ib = est.predict(
        X,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
        oob_score=False,
    )
    y_pred_oob = est.predict(
        X,
        quantiles=quantiles,
        weighted_quantile=weighted_quantile,
        aggregate_leaves_first=aggregate_leaves_first,
        oob_score=True,
        indices=-np.ones(len(X)),
    )
    assert np.all(y_pred_ib == y_pred_oob)

    # Check OOB predictions with `default_quantiles`.
    est1 = ForestRegressor(n_estimators=1, random_state=0)
    est1.fit(X, y)
    est2 = ForestRegressor(n_estimators=1, default_quantiles=quantiles, random_state=0)
    est2.fit(X, y)
    y_pred_oob1 = est1.predict(X, quantiles=quantiles)
    y_pred_oob2 = est2.predict(X)
    assert_allclose(y_pred_oob1, y_pred_oob2)

    # Check error if OOB score without `indices` do not match training count.
    with pytest.raises(ValueError):
        est.predict(X[:1], oob_score=True)

    # Check error if OOB score with `indices` do not match samples count.
    with pytest.raises(ValueError):
        est.predict(
            X,
            oob_score=True,
            indices=-np.ones(len(X) - 1),
        )

    # Check warning if not enough estimators.
    with np.errstate(divide="ignore", invalid="ignore"):
        est = ForestRegressor(
            n_estimators=4,
            max_samples=max_samples,
            bootstrap=True,
            oob_score=True,
            random_state=0,
        )
        with pytest.warns():
            est.fit(X, y)
            est.predict(
                X,
                quantiles=quantiles,
                weighted_quantile=weighted_quantile,
                aggregate_leaves_first=aggregate_leaves_first,
                oob_score=True,
            )
            y_pred = est.predict(
                X,
                quantiles=quantiles,
                weighted_quantile=weighted_quantile,
                aggregate_leaves_first=aggregate_leaves_first,
                oob_score=True,
            )
            assert np.isnan(y_pred).any()

    # Check error if no bootstrapping.
    est = ForestRegressor(n_estimators=1, bootstrap=False)
    est.fit(X, y)
    with pytest.raises(ValueError):
        est.predict(
            X,
            weighted_quantile=weighted_quantile,
            aggregate_leaves_first=aggregate_leaves_first,
            oob_score=True,
        )
    with pytest.warns(UserWarning, match="bootstrap=True"):
        assert not est._get_unsampled_masks().any()

    # Check error if number of scoring and training samples are different.
    est = ForestRegressor(n_estimators=1, bootstrap=True)
    est.fit(X, y)
    with pytest.raises(ValueError):
        est.predict(
            X[:1],
            y[:1],
            weighted_quantile=weighted_quantile,
            aggregate_leaves_first=aggregate_leaves_first,
            oob_score=True,
        )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples", [None, 0.5, 1.0, 100])
@pytest.mark.parametrize("max_samples_leaf", [None, 1])
@pytest.mark.parametrize("quantiles", [None, "mean", 0.5, [0.2, 0.5, 0.8]])
@pytest.mark.parametrize("weighted_quantile", [True, False])
@pytest.mark.parametrize("aggregate_leaves_first", [True, False])
def test_predict_oob(
    name,
    max_samples,
    max_samples_leaf,
    quantiles,
    weighted_quantile,
    aggregate_leaves_first,
):
    check_predict_oob(
        name,
        max_samples,
        max_samples_leaf,
        quantiles,
        weighted_quantile,
        aggregate_leaves_first,
    )


@pytest.mark.parametrize("method", INTERPOLATIONS + ["hazen"])
def test_nanquantile_rows(method):
    """Check that the row quantiles used for OOB predictions match np.nanquantile."""
    rng = np.random.default_rng(0)
    a = np.round(rng.normal(size=(300, 12)), 1)  # with ties
    a[rng.random(a.shape) < 0.5] = np.nan
    a[:5] = np.nan  # rows without values
    quantiles = [0.0, 0.1, 0.5, 0.75, 1.0]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # rows without values
        expected = np.nanquantile(a, quantiles, method=method, axis=1)
    assert_array_equal(_nanquantile_rows(a, quantiles, method), expected)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_predict_oob_single_sample_leaves(name):
    """Check OOB quantiles with max_samples_leaf=1 against each tree's OOB values."""
    X, y = datasets.make_regression(n_samples=200, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=10, bootstrap=True, random_state=0).fit(X, y)

    # Each tree's value for each sample, or NaN if the sample is in the tree's bootstrap.
    leaves = est.apply(X)
    y_train_leaves = np.asarray(est.forest_.y_train_leaves)
    y_train = np.asarray(est.forest_.y_train)[0]
    values = np.full(leaves.shape, np.nan)
    for tree, sample_indices in enumerate(est.estimators_samples_):
        oob = np.setdiff1d(np.arange(len(X)), sample_indices)
        values[oob, tree] = y_train[y_train_leaves[tree, leaves[oob, tree], 0, 0] - 1]

    quantiles = [0.1, 0.5, 0.9]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some samples have no OOB trees
        expected = np.nanquantile(values, quantiles, axis=1, method="averaged_inverted_cdf").T
        assert_allclose(est.predict(X, quantiles=quantiles, oob_score=True), expected)


def check_quantile_ranks_oob(name):
    """Check OOB quantile ranks."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=20, bootstrap=True, oob_score=True, random_state=0)
    est.fit(X, y)

    y_ranks = est.quantile_ranks(X, y, oob_score=True)
    assert len(y_ranks) == len(y)
    assert np.all(y_ranks >= 0)
    assert np.all(y_ranks <= 1)

    # Check OOB predicted ranks on chunks of indexed samples.
    y_ranks_chunks = np.empty(len(X))
    for indices in np.split(np.arange(len(X)), range(100, len(X), 100)):
        X_chunk, y_chunk = X[indices], y[indices]
        y_ranks_chunk = est.quantile_ranks(X_chunk, y_chunk, oob_score=True, indices=indices)
        y_ranks_chunks[indices] = y_ranks_chunk
        assert len(y_ranks_chunk) == len(X_chunk)

    # Check that chunked OOB ranks equal non-chunked OOB ranks.
    assert np.all(y_ranks_chunks >= 0)
    assert np.all(y_ranks_chunks <= 1)
    assert np.all(y_ranks == y_ranks_chunks)

    # Check that OOB ranks indexed by -1 return IB ranks.
    y_ranks_ib = est.quantile_ranks(X, y, oob_score=False)
    y_ranks_oob = est.quantile_ranks(X, y, oob_score=True, indices=-np.ones(len(X)))
    assert np.all(y_ranks_ib == y_ranks_oob)

    # Check warning if not enough estimators.
    with np.errstate(divide="ignore", invalid="ignore"):
        est = ForestRegressor(n_estimators=4, bootstrap=True, oob_score=True, random_state=0)
        with pytest.warns(UserWarning):
            est.fit(X, y)
            y_ranks = est.quantile_ranks(X, y, oob_score=True)
            assert np.isnan(y_ranks).any()

    # Check error if no bootstrapping.
    est = ForestRegressor(n_estimators=1, bootstrap=False)
    est.fit(X, y)
    with pytest.raises(ValueError):
        est.quantile_ranks(X, y, oob_score=True)

    # Check error if number of scoring and training samples are different.
    est = ForestRegressor(n_estimators=1, bootstrap=True)
    est.fit(X, y)
    with pytest.raises(ValueError):
        est.quantile_ranks(X[:1], y[:1], oob_score=True)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_quantile_ranks_oob(name):
    check_quantile_ranks_oob(name)


def check_proximity_counts_oob(name):
    """Check OOB proximity counts."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=20,
        max_samples_leaf=None,
        bootstrap=True,
        oob_score=True,
        random_state=0,
    )
    est.fit(X, y)

    proximities = est.proximity_counts(X, oob_score=True)

    # Check that OOB proximity counts match OOB bootstrap counts.
    X_leaves = est.apply(X)
    n_samples = len(X)
    bootstrap_indices = np.array(
        [
            _generate_sample_indices(e.random_state, n_samples, n_samples, None)
            for e in est.estimators_
        ]
    )
    for train_idx, train_idx_prox in enumerate(proximities):
        for proximity_idx, proximity_count in train_idx_prox:
            bootstrap_count = 0
            pairs = zip(X_leaves[train_idx], X_leaves[proximity_idx])
            for i, (train_leaf_idx, prox_leaf_idx) in enumerate(pairs):
                if train_idx in bootstrap_indices[i]:
                    continue  # skip IB trees
                if train_leaf_idx == prox_leaf_idx:
                    counts = np.sum(bootstrap_indices[i] == proximity_idx)
                    bootstrap_count += counts
            assert proximity_count == bootstrap_count

    # Check OOB proximity counts on chunks of indexed samples.
    proximities_chunks = [None] * len(X)
    for indices in np.split(np.arange(len(X)), range(100, len(X), 100)):
        X_chunk = X[indices]
        proximities_chunk = est.proximity_counts(X_chunk, oob_score=True, indices=indices)
        for i, idx in enumerate(indices):
            proximities_chunks[idx] = proximities_chunk[i]
        assert len(proximities_chunk) == len(X_chunk)

    # Check that chunked OOB proximity counts equal non-chunked OOB counts.
    assert all(x == y for x, y in zip(proximities, proximities_chunks))

    # Check that OOB proximity counts indexed by -1 return IB counts.
    proximities_ib = est.proximity_counts(X, oob_score=False)
    proximities_oob = est.proximity_counts(X, oob_score=True, indices=-np.ones(len(X)))
    assert np.all(proximities_ib == proximities_oob)

    # Check warning if not enough estimators.
    with np.errstate(divide="ignore", invalid="ignore"):
        est = ForestRegressor(
            n_estimators=4,
            max_samples_leaf=None,
            bootstrap=True,
            oob_score=True,
            random_state=0,
        )
        with pytest.warns(UserWarning):
            est.fit(X, y)
            proximities = est.proximity_counts(X, oob_score=True)
            for train_idx, train_idx_prox in enumerate(proximities):
                assert any(len(x) == 0 for x in proximities)

    # Check error if no bootstrapping.
    est = ForestRegressor(n_estimators=1, max_samples_leaf=None, bootstrap=False)
    est.fit(X, y)
    with pytest.raises(ValueError):
        est.proximity_counts(X, oob_score=True)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_proximity_counts_oob(name):
    check_proximity_counts_oob(name)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_oob_methods_validate_once(name):
    """Check that OOB methods validate inputs once, not once per tree."""
    pd = pytest.importorskip("pandas")

    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)
    X_df = pd.DataFrame(X, columns=["a", "b", "c"])

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0).fit(X_df, y)

    # A model fitted with feature names doesn't warn about them for each tree.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        y_pred = est.predict(X_df, oob_score=True)
        y_ranks = est.quantile_ranks(X_df, y, oob_score=True)
        est.proximity_counts(X_df, oob_score=True)
    assert not any("feature names" in str(w.message) for w in record)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # X without feature names, samples without OOB trees

        # Sparse inputs, which quantile_ranks validates as CSC, give the same results.
        X_sparse = sparse.csr_matrix(X)
        assert_allclose(est.predict(X_sparse, oob_score=True), y_pred)
        assert_allclose(est.quantile_ranks(X_sparse, y, oob_score=True), y_ranks)

        # Missing values only change the ranks of the samples that have them.
        X_nan = X.copy()
        X_nan[0, 0] = np.nan
        y_ranks_nan = est.quantile_ranks(X_nan, y, oob_score=True)
        assert_allclose(y_ranks_nan[1:], y_ranks[1:])


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_methods_keep_warning_filters(name, max_samples_leaf, monkeypatch):
    """Check that the methods do not change the warning filters.

    The filters apply to the whole process, so changing them (e.g., to ignore
    the warnings of the trees) is not thread-safe: concurrent calls, such as
    those of a model that is served from several threads, could leave warnings
    ignored after they return.
    """
    pd = pytest.importorskip("pandas")

    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)
    X_df = pd.DataFrame(X, columns=["a", "b", "c"])

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=5, max_samples_leaf=max_samples_leaf, bootstrap=True, random_state=0
    )

    def get_filters():
        # The action and category of each warning filter, in order.
        return [(action, category) for action, _, category, _, _ in warnings.filters]

    # Record the warning filters whenever a tree is applied.
    filters = []
    tree_class = type(est.estimator)
    tree_apply = tree_class.apply

    def apply(self, *args, **kwargs):
        filters.append(get_filters())
        return tree_apply(self, *args, **kwargs)

    monkeypatch.setattr(tree_class, "apply", apply)

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        expected = get_filters()

        est.fit(X_df, y)
        n_fit = len(filters)
        est.predict(X_df)
        est.predict(X_df, oob_score=True)
        est.quantile_ranks(X_df, y)
        est.quantile_ranks(X_df, y, oob_score=True)
        est.proximity_counts(X_df)
        est.proximity_counts(X_df, oob_score=True)

    # Fit and each of the methods apply the trees, with the filters unchanged.
    assert 0 < n_fit < len(filters)
    assert all(tree_filters == expected for tree_filters in filters)

    # A model fitted with feature names does not warn about them either.
    assert not any("feature names" in str(w.message) for w in record)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_methods_inputs_invalid(name):
    """Check that the methods reject the inputs that `apply` rejects.

    The methods apply the trees themselves, to inputs that they have validated,
    so they have to check what `apply` checks before it applies the trees.
    """
    X, y = datasets.make_regression(n_samples=100, n_features=3, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0).fit(X, y)

    # Infinite values, and missing values in a sparse matrix.
    X_inf = X.copy()
    X_inf[0, 0] = np.inf
    X_nan = X.copy()
    X_nan[0, 0] = np.nan
    X_nan = sparse.csr_matrix(X_nan)
    invalid_inputs = [(X_inf, "Input X contains infinity"), (X_nan, "Input X contains NaN")]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # OOB samples that are not the training samples

        for X_invalid, message in invalid_inputs:
            with pytest.raises(ValueError, match=message):
                est.apply(X_invalid)
            for oob_score in [False, True]:
                with pytest.raises(ValueError, match=message):
                    est.predict(X_invalid, oob_score=oob_score)
                with pytest.raises(ValueError, match=message):
                    est.quantile_ranks(X_invalid, y, oob_score=oob_score)
                with pytest.raises(ValueError, match=message):
                    est.proximity_counts(X_invalid, oob_score=oob_score)

    # A sparse matrix with 64-bit indices, if no method has converted it before.
    X_int64 = sparse.csr_matrix(X.astype(np.float32))
    X_int64.indices = X_int64.indices.astype(np.int64)
    X_int64.indptr = X_int64.indptr.astype(np.int64)

    message = "No support for np.int64 index based sparse matrices"
    for apply in [est.apply, est._apply_validated]:
        with pytest.raises(ValueError, match=message):
            apply(X_int64)


def check_monotonic_constraints(name, max_samples_leaf, missing_values):
    """Check monotonic constraints."""
    ForestRegressor = FOREST_REGRESSORS[name]

    n_samples = 1000
    n_samples_train = 900

    # Build a regression task using 5 informative features.
    X, y = datasets.make_regression(
        n_samples=n_samples,
        n_features=5,
        n_informative=5,
        random_state=0,
    )
    if missing_values:
        X[np.random.default_rng(0).random(X.shape) < 0.1] = np.nan
    train = np.arange(n_samples_train)
    test = np.arange(n_samples_train, n_samples)
    X_train = X[train]
    y_train = y[train]
    X_test = np.copy(X[test])
    y_test = np.copy(y[test])
    X_test_incr = np.copy(X_test)
    X_test_decr = np.copy(X_test)
    X_test_incr[:, 0] += 10
    X_test_decr[:, 1] += 10
    monotonic_cst = np.zeros(X.shape[1])
    monotonic_cst[0] = 1
    monotonic_cst[1] = -1

    est = ForestRegressor(
        max_samples_leaf=max_samples_leaf,
        monotonic_cst=monotonic_cst,
        max_leaf_nodes=n_samples_train,
        bootstrap=True,
    )

    for oob_score in [False, True]:
        if not oob_score:
            est.fit(X_train, y_train)
        else:
            est.fit(X_test, y_test)

        y = est.predict(X_test, oob_score=oob_score)

        score = est.score(X_test, y_test, quantiles=0.5)
        assert score > (0.6 if missing_values else 0.75)

        # Check the monotonic increase constraint.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            y_incr = est.predict(X_test_incr, oob_score=oob_score)
        assert np.all(y_incr >= y)

        # Check the monotonic decrease constraint.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            y_decr = est.predict(X_test_decr, oob_score=oob_score)
        assert np.all(y_decr <= y)

    # Check error if `max_samples_leaf` != 1.
    est = ForestRegressor(
        max_samples_leaf=None,
        monotonic_cst=monotonic_cst,
        max_leaf_nodes=n_samples_train,
        bootstrap=True,
    )
    with pytest.raises(ValueError):
        est.fit(X_train, y_train)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1])
@pytest.mark.parametrize("missing_values", [False, True])
def test_monotonic_constraints(name, max_samples_leaf, missing_values):
    check_monotonic_constraints(name, max_samples_leaf, missing_values)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_monotonic_bounds(name):
    """Check the leaf bounds for monotonicity against a node-by-node traversal."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = X[:, 0] - X[:, 1] + rng.normal(size=300)
    monotonic_cst = [1, -1, 0]

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=3, monotonic_cst=monotonic_cst, random_state=0)
    est.fit(X, y)

    y_train = np.asarray(est.forest_.y_train)[0]
    y_train_leaves = np.asarray(est.forest_.y_train_leaves)
    y_bound_leaves = np.asarray(est.forest_.y_bound_leaves)
    for i, estimator in enumerate(est.estimators_):
        tree = estimator.tree_
        paths = estimator.decision_path(X).toarray().astype(bool)
        X_leaves = estimator.apply(X)

        def mean_target(node):
            """Return the mean of the stored targets of the leaves below `node`."""
            indices = y_train_leaves[i, np.unique(X_leaves[paths[:, node]])].ravel()
            return y_train[indices[indices != 0] - 1].mean()

        stack = [(0, -np.inf, np.inf)]  # (node, lower bound, upper bound)
        while stack:
            node, lower, upper = stack.pop()
            left, right = tree.children_left[node], tree.children_right[node]
            if left == right:  # leaf
                assert_allclose(y_bound_leaves[i, node], [lower, upper])
                continue
            cst = monotonic_cst[tree.feature[node]]
            mid = np.clip((mean_target(left) + mean_target(right)) / 2, lower, upper)
            if cst == 0:
                stack += [(left, lower, upper), (right, lower, upper)]
            elif cst == 1:
                stack += [(left, lower, mid), (right, mid, upper)]
            else:
                stack += [(left, mid, upper), (right, lower, mid)]


def check_serialization(name, monotonic_cst, multi_target):
    """Check model serialization/deserialization."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)

    if multi_target:
        y = np.vstack([y, y]).T

    if monotonic_cst and not multi_target:
        monotonic_cst = [1] * X.shape[1]
    else:
        monotonic_cst = None

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=10, monotonic_cst=monotonic_cst, random_state=0)
    est.fit(X, y)

    dumped = pickle.dumps(est)
    est_loaded = pickle.loads(dumped)

    assert check_is_fitted(est_loaded) is None
    assert np.all(est.predict(X) == est_loaded.predict(X))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("monotonic_cst", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
def test_serialization(name, monotonic_cst, multi_target):
    check_serialization(name, monotonic_cst, multi_target)


class _LegacyForestPickle:
    """Pickle a forest as earlier versions did, with padded training indices."""

    def __init__(self, forest, sparse_pickle):
        self.forest = forest
        self.sparse_pickle = sparse_pickle

    def __reduce__(self):
        forest = self.forest
        y_train_leaves = np.asarray(forest.y_train_leaves)
        y_bound_leaves = np.asarray(forest.y_bound_leaves)
        state = {}
        if self.sparse_pickle:
            shape1, shape2 = y_train_leaves.shape, y_bound_leaves.shape
            state["shape1"] = shape1
            state["matrix1"] = sparse.csc_matrix(
                y_train_leaves.reshape(shape1[3], shape1[0] * shape1[1] * shape1[2])
            )
            state["shape2"] = shape2
            state["matrix2"] = sparse.csc_matrix(
                y_bound_leaves.reshape(shape2[2], shape2[0] * shape2[1])
            )
            y_train_leaves = np.empty(shape=(0, 0, 0, 0), dtype=np.int64)
            y_bound_leaves = np.empty(shape=(0, 0, 0), dtype=np.float64)
        args = (np.asarray(forest.y_train), y_train_leaves, y_bound_leaves, self.sparse_pickle)
        if np.asarray(forest.sample_weight).size > 0:
            args += (np.asarray(forest.sample_weight),)
        return (type(forest), args, state)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("sparse_pickle", [False, True])
@pytest.mark.parametrize(
    "params",
    [
        {"max_samples_leaf": 1},
        {"max_samples_leaf": None},
        {"max_samples_leaf": None, "multi_target": True},
        {"max_samples_leaf": None, "bootstrap": False, "weighted": True},
        {"max_samples_leaf": 1, "monotonic": True},
    ],
)
def test_serialization_legacy(name, sparse_pickle, params):
    """Check that a model pickled by an earlier version predicts as before."""
    params = params.copy()
    X, y = datasets.make_regression(
        n_samples=100,
        n_features=2,
        n_targets=2 if params.pop("multi_target", False) else 1,
        random_state=0,
    )
    sample_weight = None
    if params.pop("weighted", False):
        sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))
    if params.pop("monotonic", False):
        params["monotonic_cst"] = [1, -1]
    params.setdefault("bootstrap", True)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, random_state=0, **params)
    est.fit(X, y, sample_weight=sample_weight)
    assert np.asarray(est.forest_.sample_weight).size == (0 if sample_weight is None else len(y))

    # Earlier versions padded the training indices of each node with 0s.
    forest = est.forest_
    forest_loaded = pickle.loads(pickle.dumps(_LegacyForestPickle(forest, sparse_pickle)))
    assert isinstance(forest_loaded, type(forest))
    for attr in ["tree_offsets", "leaf_offsets", "y_train_indices", "y_bound_leaves"]:
        assert_array_equal(getattr(forest_loaded, attr), getattr(forest, attr))
    assert_array_equal(forest_loaded.sample_weight, forest.sample_weight)

    est_loaded = pickle.loads(pickle.dumps(est))
    est_loaded.forest_ = forest_loaded
    quantiles = [0.25, 0.5, 0.75]
    assert_array_equal(est_loaded.predict(X, quantiles), est.predict(X, quantiles))
    assert_array_equal(est_loaded.quantile_ranks(X, y), est.quantile_ranks(X, y))
    assert est_loaded.proximity_counts(X[:5]) == est.proximity_counts(X[:5])


def test_quantile_forest_validates_indices():
    """Check that the forest checks that its training indices match."""
    X, y = datasets.make_regression(n_samples=50, n_features=2, random_state=0)
    forest = RandomForestQuantileRegressor(n_estimators=3, random_state=0).fit(X, y).forest_

    QuantileForest = type(forest)
    y_train = np.asarray(forest.y_train)
    indices = {
        "tree_offsets": np.asarray(forest.tree_offsets),
        "leaf_offsets": np.asarray(forest.leaf_offsets),
        "y_train_indices": np.asarray(forest.y_train_indices),
    }

    # The padded indices of earlier versions are converted.
    forest_padded = QuantileForest(y_train, np.asarray(forest.y_train_leaves))
    for attr, values in indices.items():
        assert_array_equal(getattr(forest_padded, attr), values)

    with pytest.raises(ValueError, match="Either y_train_indices or y_train_leaves"):
        QuantileForest(y_train)
    with pytest.raises(ValueError, match="must be given with y_train_indices"):
        QuantileForest(y_train, y_train_indices=indices["y_train_indices"])
    with pytest.raises(ValueError, match="do not match"):
        QuantileForest(y_train, **{**indices, "tree_offsets": indices["tree_offsets"][1:]})
    with pytest.raises(ValueError, match="do not match"):
        QuantileForest(
            y_train, **{**indices, "y_train_indices": indices["y_train_indices"][:, 1:]}
        )
    with pytest.raises(ValueError, match="do not match"):
        QuantileForest(np.vstack([y_train, y_train]), **indices)
    with pytest.raises(ValueError, match="must have 2 outputs"):
        QuantileForest(np.vstack([y_train, y_train]), np.asarray(forest.y_train_leaves))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_serialization_memory_mapped(name, max_samples_leaf, tmp_path):
    """Check that a model loaded with read-only memory mapping works."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(
        n_estimators=5, max_samples_leaf=max_samples_leaf, bootstrap=True, random_state=0
    )
    est.fit(X, y)

    joblib.dump(est, tmp_path / "model.joblib")
    est_loaded = joblib.load(tmp_path / "model.joblib", mmap_mode="r")

    # The training indices are used as loaded, without being copied.
    for attr in ["tree_offsets", "leaf_offsets", "y_train_indices"]:
        assert not np.asarray(getattr(est_loaded.forest_, attr)).flags.writeable

    quantiles = [0.25, 0.5, 0.75]
    assert_allclose(est_loaded.predict(X, quantiles), est.predict(X, quantiles))
    assert_allclose(est_loaded.quantile_ranks(X, y), est.quantile_ranks(X, y))
    assert est_loaded.proximity_counts(X[:5]) == est.proximity_counts(X[:5])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # some samples have no OOB predictions
        assert_allclose(
            est_loaded.predict(X, quantiles, oob_score=True),
            est.predict(X, quantiles, oob_score=True),
        )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_y_train_is_array(name):
    """Check that the training targets are stored as an array, read without copying."""
    X, y = datasets.make_regression(n_samples=100, n_features=2, n_targets=2, random_state=0)

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, random_state=0).fit(X, y)

    y_train = np.asarray(est.forest_.y_train)
    assert y_train.dtype == np.float64
    assert_array_equal(y_train, np.sort(y, axis=0).T)  # sorted, one row per output
    assert np.shares_memory(y_train, np.asarray(est.forest_.y_train))  # not a copy


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_stored_on_fit(name):
    """Check that sample_weight is stored during fit."""
    X, y = datasets.make_regression(n_samples=100, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, random_state=0)
    est.fit(X, y, sample_weight=sample_weight)
    assert est.sample_weight_ is not None
    assert est.sample_weight_.shape[0] == len(y)

    est_no_weight = ForestRegressor(n_estimators=5, random_state=0)
    est_no_weight.fit(X, y)
    assert est_no_weight.sample_weight_ is None


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_sample_weight_validation(name, bootstrap):
    """Check that sample weights are accepted in any form scikit-learn accepts."""
    X, y = datasets.make_regression(n_samples=100, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))
    params = {"n_estimators": 5, "bootstrap": bootstrap, "random_state": 0}
    if bootstrap:
        params["max_samples"] = 0.5  # draws relative to the weights
    quantiles = [0.25, 0.5, 0.75]

    ForestRegressor = FOREST_REGRESSORS[name]

    # A list of weights gives the same model as an array of weights.
    est = ForestRegressor(**params).fit(X, y, sample_weight=sample_weight)
    est_list = ForestRegressor(**params).fit(X, y, sample_weight=sample_weight.tolist())
    assert isinstance(est_list.sample_weight_, np.ndarray)
    assert_allclose(est_list.predict(X, quantiles), est.predict(X, quantiles))
    if bootstrap:
        kwargs = {"quantiles": quantiles, "oob_score": True}
        assert_allclose(est_list.predict(X, **kwargs), est.predict(X, **kwargs))

    # A scalar weight is applied to every sample.
    est = ForestRegressor(**params).fit(X, y, sample_weight=np.full(len(y), 2.0))
    est_scalar = ForestRegressor(**params).fit(X, y, sample_weight=2.0)
    assert_array_equal(est_scalar.sample_weight_, np.full(len(y), 2.0))
    assert_allclose(est_scalar.predict(X, quantiles), est.predict(X, quantiles))

    # Weights that only support conversion to an array work too.
    est = ForestRegressor(n_estimators=5, bootstrap=bootstrap, random_state=0)
    check_sample_weights_not_an_array(name, est)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_predict(name):
    """Check that predictions work with sample_weight."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=10, bootstrap=True, random_state=0)
    est.fit(X, y, sample_weight=sample_weight)

    y_pred = est.predict(X, quantiles=[0.25, 0.5, 0.75])
    assert y_pred.shape == (len(X), 3)
    assert not np.isnan(y_pred).any()

    # Predictions with sample_weight should differ from uniform weights.
    est_uniform = ForestRegressor(n_estimators=10, bootstrap=True, random_state=0)
    est_uniform.fit(X, y)
    y_pred_uniform = est_uniform.predict(X, quantiles=[0.25, 0.5, 0.75])
    assert not np.allclose(y_pred, y_pred_uniform)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_oob(name):
    """Check that OOB predictions work with sample_weight."""
    X, y = datasets.make_regression(n_samples=500, n_features=8, noise=0.1, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=20, bootstrap=True, oob_score=True, random_state=0)
    est.fit(X, y, sample_weight=sample_weight)

    y_pred = est.predict(X, quantiles=[0.2, 0.5, 0.8], oob_score=True)
    assert y_pred.shape == (len(X), 3)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_unsampled_indices(name):
    """Check that the unsampled indices use sample_weight."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0)
    est.fit(X, y, sample_weight=sample_weight)

    unsampled = get_unsampled_indices(est, est.estimators_[0])

    # The samples left out of the bootstrap sample that scikit-learn drew by weight.
    expected = np.setdiff1d(np.arange(len(X)), est.estimators_samples_[0])
    assert len(unsampled) > 0
    assert_array_equal(unsampled, expected)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_proximity_counts(name):
    """Check that proximity_counts works with sample_weight."""
    X, y = datasets.make_regression(n_samples=100, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    ForestRegressor = FOREST_REGRESSORS[name]

    est = ForestRegressor(n_estimators=5, bootstrap=True, random_state=0)
    est.fit(X, y, sample_weight=sample_weight)

    proximities = est.proximity_counts(X)
    assert len(proximities) == len(X)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
def test_sample_weight_zero_weight_targets(name, bootstrap, multi_target):
    """Exclude zero-weight samples using their original training indices."""
    X = np.zeros((4, 1))
    y = np.array([10, 40, 20, 30])
    if multi_target:
        y = np.column_stack((y, -y))
    sample_weight = np.array([0, 1, 1, 1])
    quantiles = [0.0, 0.5, 1.0]
    est = FOREST_REGRESSORS[name](
        n_estimators=1, bootstrap=bootstrap, max_samples_leaf=None, random_state=0
    )
    est.fit(X, y, sample_weight=sample_weight)

    indices = est.estimators_samples_[0]
    indices = indices[sample_weight[indices] > 0]
    expected = np.quantile(y[indices], quantiles, axis=0, method="averaged_inverted_cdf").T
    assert_allclose(est.predict(X[:1], quantiles=quantiles), expected[np.newaxis])


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_sample_weight_single_sample(name, bootstrap, multi_target, max_samples_leaf):
    """Keep weight indexing valid for one training sample and any output count."""
    X = [[0]]
    y = [[2, -2]] if multi_target else [2]
    est = FOREST_REGRESSORS[name](
        n_estimators=1,
        bootstrap=bootstrap,
        max_samples_leaf=max_samples_leaf,
        random_state=0,
    )
    est.fit(X, y, sample_weight=[1])
    assert_allclose(est.predict(X), y)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("multi_target", [False, True])
def test_sample_weight_bootstrap_more_than_n_samples(name, multi_target):
    """Collect weighted bootstrap rows when their count exceeds the training size."""
    X = np.zeros((4, 1))
    y = np.array([10, 40, 20, 30])
    if multi_target:
        y = np.column_stack((y, -y))
    sample_weight = np.full(len(X), 2.0)
    quantiles = [0.0, 0.5, 1.0]
    est = FOREST_REGRESSORS[name](
        n_estimators=1,
        bootstrap=True,
        max_samples=1.0,
        max_samples_leaf=None,
        random_state=0,
    )
    est.fit(X, y, sample_weight=sample_weight)

    indices = est.estimators_samples_[0]
    assert len(indices) == 2 * len(X)
    expected = np.quantile(y[indices], quantiles, axis=0, method="averaged_inverted_cdf").T
    assert_allclose(est.predict(X[:1], quantiles=quantiles), expected[np.newaxis])


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_sample_weight_mean_matches_forest(name, bootstrap):
    """Check that weighted mean predictions match the scikit-learn forest."""
    X, y = datasets.make_regression(n_samples=300, n_features=4, noise=10, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))
    X_test = np.random.default_rng(1).normal(size=(50, 4))
    params = {"n_estimators": 10, "bootstrap": bootstrap, "min_samples_leaf": 5, "random_state": 0}

    ForestRegressor = FOREST_REGRESSORS[name]
    BaseForestRegressor = {
        "ExtraTreesQuantileRegressor": ExtraTreesRegressor,
        "RandomForestQuantileRegressor": RandomForestRegressor,
    }[name]

    est = ForestRegressor(max_samples_leaf=None, **params).fit(X, y, sample_weight=sample_weight)
    forest = BaseForestRegressor(**params).fit(X, y, sample_weight=sample_weight)

    # The forest averages the trees' leaf values, which are weighted means.
    for weighted_quantile in [True, False]:
        y_pred = est.predict(
            X_test,
            quantiles="mean",
            weighted_quantile=weighted_quantile,
            aggregate_leaves_first=False,
        )
        assert_allclose(y_pred, forest.predict(X_test))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
def test_sample_weight_median_matches_forest(name, bootstrap):
    """Check that weighted medians match the scikit-learn absolute error forest."""
    X, y = datasets.make_regression(n_samples=300, n_features=3, noise=10, random_state=1)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))
    X_test = np.random.default_rng(1).normal(size=(50, 3))
    params = {
        "criterion": "absolute_error",
        "n_estimators": 5,
        "bootstrap": bootstrap,
        "min_samples_leaf": 5,
        "random_state": 0,
    }

    ForestRegressor = FOREST_REGRESSORS[name]
    BaseForestRegressor = {
        "ExtraTreesQuantileRegressor": ExtraTreesRegressor,
        "RandomForestQuantileRegressor": RandomForestRegressor,
    }[name]

    est = ForestRegressor(max_samples_leaf=None, **params).fit(X, y, sample_weight=sample_weight)
    forest = BaseForestRegressor(**params).fit(X, y, sample_weight=sample_weight)

    # Each tree's leaf values are the weighted medians of the leaf samples.
    kwargs = {"interpolation": "averaged_inverted_cdf", "aggregate_leaves_first": False}
    assert_allclose(est.predict(X_test, quantiles=0.5, **kwargs), forest.predict(X_test))


@pytest.mark.parametrize("aggregate_leaves_first", [True, False])
def test_sample_weight_repeated_samples(aggregate_leaves_first):
    """Check that integer weights count like repeated samples."""
    X, y = datasets.make_regression(n_samples=300, n_features=4, noise=10, random_state=0)
    sample_weight = np.random.default_rng(0).integers(1, 4, size=len(y))
    X_repeated = np.repeat(X, sample_weight, axis=0)
    y_repeated = np.repeat(y, sample_weight)
    X_test = np.random.default_rng(1).normal(size=(50, 4))

    # Without bootstrapping, shallow trees are the same for both training sets.
    params = {
        "n_estimators": 5,
        "max_samples_leaf": None,
        "bootstrap": False,
        "max_depth": 4,
        "max_features": 2,
        "random_state": 0,
    }
    est = RandomForestQuantileRegressor(**params).fit(X, y, sample_weight=sample_weight)
    est_repeated = RandomForestQuantileRegressor(**params).fit(X_repeated, y_repeated)

    # Means and ranks depend only on the relative weights, so they are equal.
    kwargs = {"aggregate_leaves_first": aggregate_leaves_first}
    for weighted_leaves in [False, True]:
        kwargs_mean = {"quantiles": "mean", "weighted_leaves": weighted_leaves, **kwargs}
        assert_allclose(
            est.predict(X_test, **kwargs_mean), est_repeated.predict(X_test, **kwargs_mean)
        )
    y_test = np.random.default_rng(2).choice(y, size=len(X_test))  # scores equal to targets
    for kind in ["weak", "strict", "mean"]:
        assert_allclose(
            est.quantile_ranks(X_test, y_test, kind=kind, **kwargs),
            est_repeated.quantile_ranks(X_test, y_test, kind=kind, **kwargs),
        )
    y_test = y_test + 0.5  # scores between targets
    assert_allclose(
        est.quantile_ranks(X_test, y_test, kind="rank", **kwargs),
        est_repeated.quantile_ranks(X_test, y_test, kind="rank", **kwargs),
    )

    # Inverted CDF quantiles depend only on the relative weights, so they are
    # equal too, even at exact fractions of the samples.
    quantiles = [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]
    for interpolation in INVERTED_CDF_INTERPOLATIONS:
        kwargs_quantiles = {"quantiles": quantiles, "interpolation": interpolation, **kwargs}
        assert_array_equal(
            est.predict(X_test, **kwargs_quantiles),
            est_repeated.predict(X_test, **kwargs_quantiles),
        )


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("bootstrap", [False, True])
@pytest.mark.parametrize("multi_target", [False, True])
@pytest.mark.parametrize("interpolation", ["linear", "averaged_inverted_cdf"])
def test_sample_weight_leaf_quantiles(name, bootstrap, multi_target, interpolation):
    """Check that predictions are weighted quantiles of the leaf samples."""
    X, y = datasets.make_regression(n_samples=200, n_features=2, n_targets=2, random_state=0)
    y = y if multi_target else y[:, :1]
    rng = np.random.default_rng(0)
    sample_weight = rng.uniform(0.1, 2.0, size=len(y))
    sample_weight[:10] = 0
    X_test = rng.normal(size=(20, 2))

    est = FOREST_REGRESSORS[name](
        n_estimators=1,
        bootstrap=bootstrap,
        max_samples_leaf=None,
        min_samples_leaf=10,
        random_state=0,
    )
    est.fit(X, y if multi_target else y[:, 0], sample_weight=sample_weight)

    # Each sample counts once for each time it is drawn for the tree and, if
    # the tree is fit with the weights (unless the bootstrap samples are drawn
    # in proportion to them), relative to the average positive weight.
    leaf_weight = np.ones(len(y))
    if bootstrap:
        leaf_weight = np.bincount(est.estimators_samples_[0], minlength=len(y)).astype(float)
    if not bootstrap:
        leaf_weight *= sample_weight / sample_weight[sample_weight > 0].mean()

    quantiles = [0.1, 0.5, 0.9]
    expected = np.empty((len(X_test), y.shape[1], len(quantiles)))
    X_train_leaves = est.apply(X)[:, 0]
    for i, leaf in enumerate(est.apply(X_test)[:, 0]):
        in_leaf = (X_train_leaves == leaf) & (leaf_weight > 0)
        for j in range(y.shape[1]):
            inputs, weights = y[in_leaf, j].tolist(), leaf_weight[in_leaf].tolist()
            expected[i, j] = calc_weighted_quantile(
                inputs, weights, quantiles, interpolation.encode()
            )
    y_pred = est.predict(X_test, quantiles=quantiles, interpolation=interpolation)
    assert_allclose(y_pred, expected if multi_target else expected[:, 0])


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, 5, None])
@pytest.mark.parametrize("interpolation", ["linear", "averaged_inverted_cdf"])
def test_sample_weight_scale(name, max_samples_leaf, interpolation):
    """Check that only relative weights matter, and that equal weights do nothing."""
    X, y = datasets.make_regression(n_samples=300, n_features=4, noise=10, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))
    X_test = np.random.default_rng(1).normal(size=(50, 4))
    y_test = np.random.default_rng(2).choice(y, size=len(X_test))

    # Leaves of at least 5 samples, so that the trees do not depend on the scale.
    ForestRegressor = FOREST_REGRESSORS[name]
    params = {
        "n_estimators": 5,
        "bootstrap": False,
        "max_samples_leaf": max_samples_leaf,
        "min_samples_leaf": 5,
        "random_state": 0,
    }

    def get_predictions(sample_weight):
        est = ForestRegressor(**params).fit(X, y, sample_weight=sample_weight)
        y_pred = est.predict(X_test, quantiles=[0.1, 0.5, 0.9], interpolation=interpolation)
        return np.column_stack([y_pred, est.quantile_ranks(X_test, y_test)])

    # Weights multiplied by a constant give the same predictions.
    expected = get_predictions(sample_weight)
    for scale in [0.001, 100]:
        assert_allclose(get_predictions(scale * sample_weight), expected)

    # Equal weights give the same predictions as no weights.
    assert_allclose(get_predictions(np.full(len(y), 3.0)), get_predictions(None))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_sample_weight_leaf_below_average(name, interpolation):
    """Check a leaf whose samples all have below-average weights.

    A sample of average weight counts as one sample, so such a leaf's samples
    have weights below 1 (e.g., 1/50.5 each). Equal weights must still give the
    quantiles of no weights, not the largest sample for every quantile.
    """
    X = [[0.0], [0.0], [1.0], [1.0]]
    y = [0.0, 10.0, 100.0, 100.0]
    kwargs = {"quantiles": [0.0, 0.1, 0.5, 0.9, 1.0], "interpolation": interpolation}

    ForestRegressor = FOREST_REGRESSORS[name]
    est = ForestRegressor(n_estimators=1, bootstrap=False, max_samples_leaf=None, random_state=0)

    expected = est.fit(X, y).predict([[0.0]], **kwargs)
    for sample_weight in [[1, 1, 100, 100], [1, 1, 7, 7], [1, 1, 3, 3]]:
        y_pred = est.fit(X, y, sample_weight=sample_weight).predict([[0.0]], **kwargs)
        assert_allclose(y_pred, expected)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("multi_target", [False, True])
def test_sample_weight_single_sample_leaves(name, multi_target):
    """Check that a leaf with one sample keeps it in proportion to its weight."""
    X = np.zeros((2, 1))  # one leaf
    y = np.array([[0.0, 0.0], [1.0, -1.0]])
    y = y if multi_target else y[:, 0]
    est = FOREST_REGRESSORS[name](n_estimators=400, bootstrap=False, random_state=0)
    est.fit(X, y, sample_weight=[1, 3])

    # The second sample, with weight 3, is kept by about 3/4 of the trees. Its
    # targets are second when sorted for the first output, and first for the
    # second output.
    y_train_leaves = np.asarray(est.forest_.y_train_leaves)
    kept_second = y_train_leaves[:, 0, 0, 0] == 2
    assert abs(kept_second.mean() - 0.75) < 0.05
    if multi_target:
        assert_array_equal(y_train_leaves[:, 0, 1, 0] == 1, kept_second)

    # The kept samples are not weighted again in predictions.
    assert np.asarray(est.forest_.sample_weight).size == 0
    assert_allclose(est.predict(X[:1], quantiles="mean")[0], np.mean(y[1 * kept_second], axis=0))


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
def test_sample_weight_serialization(name, tmp_path):
    """Check that the leaf weights are pickled and memory-mapped."""
    X, y = datasets.make_regression(n_samples=200, n_features=4, random_state=0)
    sample_weight = np.random.default_rng(0).uniform(0.1, 2.0, size=len(y))

    est = FOREST_REGRESSORS[name](
        n_estimators=5,
        bootstrap=False,
        max_samples_leaf=None,
        min_samples_leaf=5,
        random_state=0,
    )
    est.fit(X, y, sample_weight=sample_weight)
    assert np.asarray(est.forest_.sample_weight).shape == (1, len(y))

    path = tmp_path / "est.joblib"
    joblib.dump(est, path)
    for est_loaded in [pickle.loads(pickle.dumps(est)), joblib.load(path, mmap_mode="r")]:
        assert_array_equal(est_loaded.forest_.sample_weight, est.forest_.sample_weight)
        quantiles = [0.25, 0.5, 0.75]
        assert_allclose(est_loaded.predict(X, quantiles), est.predict(X, quantiles))
        assert_allclose(est_loaded.quantile_ranks(X, y), est.quantile_ranks(X, y))

    # Without weights, pickles carry no weights.
    est.fit(X, y)
    assert np.asarray(pickle.loads(pickle.dumps(est.forest_)).sample_weight).size == 0

    # Check error if the weights do not have the shape of the targets.
    QuantileForest = type(est.forest_)
    y_train = np.asarray(est.forest_.y_train)
    y_train_leaves = np.asarray(est.forest_.y_train_leaves)
    with pytest.raises(ValueError, match="sample_weight must have the shape of y_train"):
        QuantileForest(y_train, y_train_leaves, sample_weight=np.ones((1, len(y) + 1)))


def test_calc_quantile():
    """Check quantile calculations."""
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    interpolations = [b"linear", b"lower", b"higher", b"midpoint", b"nearest"]

    inputs = [
        [1],
        [2],
        [2, 3],
        [2, 3, 4],
        [1, 1, 1, 1, 1],
        [1, 2],
        [1, 2, 2, 2, 2, 2],
        [1, 2, 3],
        [1, 2, 3, 3, 3, 3, 3],
        [1, 1, 2],
        [15, 20, 35, 40, 50],
        [3, 20, 20, 1, 1, 1, 40],
    ]

    # Check that output for non-empty lists is equal to ``np.quantile``.
    for interpolation in interpolations:
        kwargs1 = {"interpolation": interpolation}
        kwargs2 = {"method": interpolation.decode()}
        for i in inputs:
            actual = calc_quantile(i, quantiles, **kwargs1)
            expected = [np.quantile(i, q, **kwargs2) for q in quantiles]
            assert_allclose(actual, expected)

    # Check that linear interpolation at 0.5 quantile equals median.
    for i in inputs:
        actual = calc_quantile(i, [0.5], interpolation=b"linear")
        expected = [np.median(i)]
        assert_allclose(actual, expected)

    # Check mean.
    for i in inputs:
        actual = calc_mean(i)
        expected = [np.mean(i)]
        assert_allclose(actual, expected)

    # Check that quantile order is respected.
    for i in inputs:
        for q in [quantiles, quantiles[::-1]]:
            actual = calc_quantile(i, q)
            for idx in range(len(quantiles) - 1):
                if q[idx] <= q[idx + 1]:
                    assert np.all(np.less_equal(actual[idx], actual[idx + 1]))
                else:
                    assert np.all(np.less_equal(actual[idx + 1], actual[idx]))

    inputs = []

    # Check that empty array is returned for empty list.
    actual = calc_quantile(inputs, quantiles)
    expected = []
    assert_array_equal(actual, expected)

    inputs = [2, 4, 3]

    # Check that sorting is correctly applied.
    actual1 = calc_quantile(inputs, quantiles, issorted=True)
    actual2 = calc_quantile(inputs, quantiles, issorted=False)
    assert actual1 != actual2

    # Check error if invalid parameters.
    with pytest.raises(TypeError):
        calc_quantile([1, 2], 0.5)
    with pytest.raises(TypeError):
        calc_quantile([1, 2], [0.5], interpolation=None)


def test_calc_weighted_quantile():
    """Check weighted quantile calculations."""
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    interpolations = [b"linear", b"lower", b"higher", b"midpoint", b"nearest"]

    def _dicts_to_weighted_inputs(input_dicts):
        """Convert dicts to lists of inputs and weights."""
        for d in input_dicts:
            inputs = []
            weights = []
            for k, v in d.items():
                inputs.extend([k])
                weights.extend([v])
            yield inputs, weights

    def _dicts_to_unweighted_inputs(input_dicts):
        """Convert dicts to expanded lists of inputs."""
        for d in input_dicts:
            inputs = []
            for k, v in d.items():
                if v > 0:
                    inputs.extend([k] * v)
            yield inputs

    def _dicts_to_input_pairs(input_dicts):
        """Convert dicts to pairs of weighted and unweighted inputs."""
        weighted = _dicts_to_weighted_inputs(input_dicts)
        unweighted = _dicts_to_unweighted_inputs(input_dicts)
        return zip(weighted, unweighted)

    # Dicts of inputs and frequency counts (weights).
    inputs = [
        {1: 1},
        {2: 1, 3: 0},
        {2: 1, 3: 1},
        {2: 1, 3: 1, 4: 1},
        {1: 5, 2: 0, 3: 0},
        {1: 1, 2: 1},
        {1: 1, 2: 5},
        {1: 1, 2: 1, 3: 1},
        {1: 1, 2: 1, 3: 5},
        {1: 2, 2: 1, 3: 0},
        {15: 1, 20: 1, 35: 1, 40: 1, 50: 1},
        {3: 1, 20: 2, 1: 3, 40: 1},
    ]

    # Check that output for non-empty dicts is equal to ``np.quantile``.
    for interpolation in interpolations:
        kwargs1 = {"interpolation": interpolation}
        kwargs2 = {"method": interpolation.decode()}
        for (i1, w1), i2 in _dicts_to_input_pairs(inputs):
            actual = calc_weighted_quantile(i1, w1, quantiles, **kwargs1)
            expected = [np.quantile(i2, q, **kwargs2) for q in quantiles]
            assert_allclose(actual, expected)

    # Check that linear interpolation at 0.5 quantiles equals median.
    for (i1, w1), i2 in _dicts_to_input_pairs(inputs):
        actual = calc_weighted_quantile(i1, w1, [0.5], interpolation=b"linear")
        expected = [np.median(i2)]
        assert_allclose(actual, expected)

    # Check mean.
    for (i1, w1), i2 in _dicts_to_input_pairs(inputs):
        actual = calc_weighted_mean(i1, w1)
        expected = [np.mean(i2)]
        assert_allclose(actual, expected)

    # Check that quantile order is respected.
    for i1, w1 in _dicts_to_weighted_inputs(inputs):
        for q in [quantiles, quantiles[::-1]]:
            actual = calc_weighted_quantile(i1, w1, q)
            for idx in range(len(quantiles) - 1):
                if q[idx] <= q[idx + 1]:
                    assert np.all(np.less_equal(actual[idx], actual[idx + 1]))
                else:
                    assert np.all(np.less_equal(actual[idx + 1], actual[idx]))

    inputs = [1, 2, 3, 3, 3, 3, 3, 3, 4, 5]
    weights = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1]

    # Check that repeat inputs are calculated correctly.
    actual = calc_weighted_quantile(inputs, weights, quantiles)
    expected = [np.quantile(inputs, q) for q in quantiles]
    assert_allclose(actual, expected)

    inputs = [
        {1: 0},
        {2: 0},
        {1: 0, 2: 0},
    ]

    # Check that empty array is returned for weights that sum to 0.
    actual = [
        calc_weighted_quantile(i, w, quantiles) for i, w in _dicts_to_weighted_inputs(inputs)
    ]
    expected = [[], [], []]
    assert_array_equal(actual, expected)

    inputs = np.array([], dtype=np.float64)
    weights = np.array([], dtype=np.int32)

    # Check that empty array is returned for empty lists.
    actual = calc_weighted_quantile(inputs, weights, quantiles)
    expected = []
    assert_array_equal(actual, expected)

    # Check that empty array is returned for empty quantiles.
    for interpolation in INTERPOLATIONS:
        for issorted in [True, False]:
            actual = calc_weighted_quantile(
                [2, 4, 3], [1, 0, 1], [], interpolation.encode(), issorted=issorted
            )
            assert_array_equal(actual, [])

    inputs = [2, 4, 3]
    weights = [1, 1, 1]

    # Check that sorting is correctly applied.
    actual1 = calc_weighted_quantile(inputs, weights, quantiles, issorted=True)
    actual2 = calc_weighted_quantile(inputs, weights, quantiles, issorted=False)
    assert actual1 != actual2

    # Check error if invalid parameters.
    with pytest.raises(TypeError):
        calc_weighted_quantile([1, 2], [1, 1], 0.5)
    with pytest.raises(TypeError):
        calc_weighted_quantile([1, 2], [1, 1], [0.5], interpolation=None)


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_calc_quantile_matches_numpy(interpolation):
    """Check that quantiles match NumPy, including weights given as repeats."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 15))
        inputs = np.sort(rng.integers(0, 5, size=n).astype(float))  # many ties
        weights = rng.integers(0, 4, size=n).astype(float)  # some zero weights
        weights[rng.integers(n)] += 1
        repeated = np.repeat(inputs, weights.astype(int))

        # Include quantiles that land exactly on a rank of the repeated values,
        # or on a fraction of the inputs or repeated values (for inverted CDFs).
        quantiles = list(rng.random(3)) + [0.0, 1.0]
        if len(repeated) > 1:
            quantiles += list(rng.integers(0, len(repeated), size=3) / (len(repeated) - 1))
        quantiles += list(rng.integers(0, n + 1, size=2) / n)
        quantiles += list(rng.integers(0, len(repeated) + 1, size=2) / len(repeated))

        expected = np.quantile(inputs, quantiles, method=interpolation)
        actual = calc_quantile(inputs, quantiles, interpolation.encode(), issorted=True)
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

        expected = np.quantile(repeated, quantiles, method=interpolation)
        actual = calc_weighted_quantile(
            inputs, weights, quantiles, interpolation.encode(), issorted=True
        )
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("C, method", [(0, "weibull"), (0.5, "hazen"), (1, "linear")])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_calc_quantile_rank_constant(C, method, interpolation):
    """Check quantiles for each constant C in the rank, including weighted ones."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 15))
        inputs = np.sort(rng.integers(0, 5, size=n).astype(float))  # many ties
        weights = rng.integers(0, 4, size=n).astype(float)  # some zero weights
        weights[rng.integers(n)] += 1
        repeated = np.repeat(inputs, weights.astype(int))
        n_repeated = len(repeated)

        # Include the ends, which C < 1 can index past, and exact ranks.
        quantiles = list(rng.random(3)) + [0.0, 1.0]
        if n_repeated + 1 - 2 * C > 0:
            ranks = rng.integers(0, n_repeated, size=3)
            quantiles += list((ranks + 1 - C) / (n_repeated + 1 - 2 * C))

        kwargs = {"issorted": True, "C": C}
        expected = calc_quantile(repeated, quantiles, interpolation.encode(), **kwargs)
        if interpolation == "linear":
            # Check against NumPy's method for this constant.
            assert_allclose(
                expected, np.quantile(repeated, quantiles, method=method), rtol=1e-12, atol=1e-12
            )

        # Check that integer weights match the quantiles of the repeated values.
        actual = calc_weighted_quantile(
            inputs, weights, quantiles, interpolation.encode(), **kwargs
        )
        assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_calc_weighted_quantile_ignores_zero_weights(interpolation):
    """Check that zero-weight inputs never affect the weighted quantile."""
    inputs = [-0.7, -0.1, 0.2, 1.1, 1.5]
    weights = [0, 3, 3, 0, 0]

    # The lowest input has zero weight, so q=0 must return the next input.
    actual = calc_weighted_quantile(inputs, weights, [0.0, 1.0], interpolation.encode())
    assert_allclose(actual, [-0.1, 0.2])

    # Fractional weights: q=1 must reach the last input with positive weight.
    actual = calc_weighted_quantile([0.0, 1.0], [1.0, 0.05], [1.0], interpolation.encode())
    assert_allclose(actual, [1.0])


@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_calc_weighted_quantile_weights_below_one(interpolation):
    """Check quantiles of inputs with weights below 1.

    An input with weight below 1 occupies a single rank, so the quantiles still
    run from the first input to the last, without jumps.
    """
    quantiles = [0.0, 0.1, 0.5, 0.9, 1.0]

    # Equal weights give the unweighted quantiles at any scale, such as weights
    # of 1/50.5, which once gave the last input for every quantile.
    expected = np.quantile([0.0, 10.0], quantiles, method=interpolation)
    for weight in [1.0, 0.5, 0.25, 1 / 50.5, 1e-200]:
        actual = calc_weighted_quantile(
            [0.0, 10.0], [weight, weight], quantiles, interpolation.encode()
        )
        assert_allclose(actual, expected)

    # The first and last inputs are the 0 and 1 quantiles, whatever their weights.
    for weights in [[0.5, 5.0], [5.0, 0.5], [0.01, 0.02], [1e-18, 1e-18, 2.0]]:
        inputs = [0.0, 1.0, 2.0][: len(weights)]
        actual = calc_weighted_quantile(inputs, weights, [0.0, 1.0], interpolation.encode())
        assert_array_equal(actual, [inputs[0], inputs[-1]])

    # An input with weight 1/2 between inputs with weight 1 is halfway between
    # them, so the quantiles are those of three evenly spaced inputs (and
    # linear interpolation no longer jumps from 2.5 to 5 at q=1/3).
    quantiles = [0.0, 0.2, 1 / 3, 0.5, 0.6, 2 / 3, 0.9, 1.0]
    actual = calc_weighted_quantile(
        [0.0, 5.0, 10.0], [1.0, 0.5, 1.0], quantiles, interpolation.encode()
    )
    expected = np.quantile([0.0, 5.0, 10.0], quantiles, method=interpolation)
    assert_allclose(actual, expected)

    # Exact ties for "nearest" go to the even index, as for unweighted inputs:
    # weights of 1/2, 1, 1/2 also space the inputs evenly, with exact ranks.
    actual = calc_weighted_quantile(
        [0.0, 10.0, 20.0], [0.5, 1.0, 0.5], [0.25, 0.75], interpolation.encode()
    )
    expected = np.quantile([0.0, 10.0, 20.0], [0.25, 0.75], method=interpolation)
    assert_array_equal(actual, expected)

    # Equal fractional weights must preserve exact ranks and nearest ties.
    inputs = [0.0, 1.0, 2.0]
    quantiles = [0.25, 0.5, 0.75]
    actual = calc_weighted_quantile(inputs, [0.4] * 3, quantiles, interpolation.encode())
    assert_array_equal(actual, np.quantile(inputs, quantiles, method=interpolation))

    # Normalization before accumulation also preserves ties when mixed
    # fractional weights are rescaled.
    actual = calc_weighted_quantile(
        inputs, [0.025, 0.05, 0.025], quantiles, interpolation.encode()
    )
    assert_array_equal(actual, np.quantile(inputs, quantiles, method=interpolation))

    # An exact rank stays exact when the largest weight is not a power of two.
    actual = calc_weighted_quantile(inputs, [0.25, 0.5, 0.75], [0.375], interpolation.encode())
    assert_array_equal(actual, [1.0])

    if interpolation == "nearest":
        inputs = [0.0, 10.0, 20.0, 30.0]
        for weights in [[0.25, 0.125, 0.5, 0.5], [0.5, 0.25, 1.0, 1.0]]:
            assert_array_equal(calc_weighted_quantile(inputs, weights, [0.75], b"nearest"), [20.0])

        # A fraction just past the midpoint can round to 0.5.
        actual = calc_weighted_quantile(
            [0.0, 10.0, 20.0], [0.5, 0.5, 0.5 + 2**-53], [0.25], b"nearest"
        )
        assert_array_equal(actual, [10.0])

        # A frequency rank slightly above an even integer is not that integer.
        actual = calc_weighted_quantile(inputs, [2**-53, 3.0, 3.0, 2**-53], [0.5], b"nearest")
        assert_array_equal(actual, [20.0])

        # At large ranks the residual may itself hold an even integer.
        weights = [0.5, 2.5, 2**54, 2**54, 2.5, 0.5]
        actual = calc_weighted_quantile(list(range(6)), weights, [0.5], b"nearest")
        assert_array_equal(actual, [2.0])

    if interpolation == "lower":
        # Just below the next rank, a fraction can round to 1.
        actual = calc_weighted_quantile(
            [0.0, 10.0, 20.0], [0.5, 0.5, 0.5 - 2**-54], [0.5], b"lower"
        )
        assert_array_equal(actual, [0.0])

    # An input with weight below 1 still bends the interpolation, however small
    # its weight.
    if interpolation == "linear":
        actual = calc_weighted_quantile([0.0, 9.0, 10.0], [1.0, 1e-6, 1.0], [0.5], b"linear")
        assert_allclose(actual, [9.0])

        # Two tiny weights after a unit weight still span a distinct gap.
        weights = [1.0, 2**-53, 2**-53, 1.0]
        actual = calc_weighted_quantile([0.0, 3.0, 8.0, 10.0], weights, [0.5], b"linear")
        assert_array_equal(actual, [5.5])


@pytest.mark.parametrize("C", [0, 0.5, 1])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_calc_weighted_quantile_fractional_weights(C, interpolation):
    """Check weighted quantiles of fractional weights, including weights below 1.

    The quantiles never decrease, stay between the first and last inputs (which
    they reach at q=0 and q=1 for C=1), and only depend on the relative weights
    if those are all at most 1, so that equal weights at most 1 give unweighted
    quantiles.
    """
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 10))
        inputs = np.sort(rng.integers(0, 5, size=n).astype(float))  # many ties
        weights = rng.choice([0, 1e-12, 0.05, 0.3, 0.5, 1, 1.5, 3], size=n)
        weights[rng.integers(n)] += 0.2
        kwargs = {"interpolation": interpolation.encode(), "issorted": True, "C": C}

        quantiles = list(np.linspace(0, 1, 201))
        actual = np.asarray(calc_weighted_quantile(inputs, weights, quantiles, **kwargs))
        positive = inputs[weights > 0]
        assert np.all(np.diff(actual) >= 0)
        assert positive.min() <= actual.min() and actual.max() <= positive.max()
        if C == 1:
            assert actual[0] == positive.min() and actual[-1] == positive.max()

        # Scaling weights that are all at most 1 does not change the quantiles.
        quantiles = [0.0, 1.0] + list(rng.random(6))
        weights = weights / (2 * weights.max())
        expected = calc_weighted_quantile(inputs, weights, quantiles, **kwargs)
        for scale in [0.5, 1e-6, 1e-200]:
            actual = calc_weighted_quantile(inputs, scale * weights, quantiles, **kwargs)
            assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

        # Equal weights at most 1 give the unweighted quantiles.
        expected = calc_quantile(inputs, quantiles, **kwargs)
        for weight in [1.0, 0.3, 1e-9]:
            actual = calc_weighted_quantile(inputs, np.full(n, weight), quantiles, **kwargs)
            assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("C", [0, 0.5, 1])
@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_calc_weighted_quantile_tied_inputs(C, interpolation):
    """Check that the order and negligible weights of tied inputs do not matter."""

    def calc(inputs, weights, quantiles, method=interpolation):
        return np.array(
            calc_weighted_quantile(inputs, weights, quantiles, method.encode(), True, C)
        )

    # Random quantiles, so that no exact tie decides "nearest".
    quantiles = np.random.default_rng(0).random(50)
    mirrored = {"lower": "higher", "higher": "lower"}.get(interpolation, interpolation)
    inputs = np.array([0.0, 1.0, 1.0, 1.0, 1.0, 2.0])
    weights = np.array([1.0, 0.2, 2.0, 0.05, 0.0, 0.5])
    expected = calc(inputs, weights, quantiles)
    for tied in itertools.permutations(weights[1:5]):
        w = np.r_[weights[0], tied, weights[5]]
        assert_allclose(calc(inputs, w, quantiles), expected, atol=1e-12)
        # Negated inputs give the negated quantiles.
        actual = -calc(-inputs[::-1], w[::-1], 1 - quantiles, mirrored)
        assert_allclose(actual, expected, atol=1e-12)

    # A tied input of negligible weight, at either end of a run.
    for index, value in [(0, 0.0), (1, 1.0), (5, 1.0), (6, 2.0)]:
        actual = calc(np.insert(inputs, index, value), np.insert(weights, index, 1e-12), quantiles)
        assert_allclose(actual, expected, atol=1e-10)


def test_calc_weighted_quantile_tied_inputs_values():
    """Check the quantiles of tied inputs against ranks computed by hand."""
    quantiles = [0.1, 0.3, 0.5, 0.75, 0.9]

    # The tie has weight 2.2 and its heaviest weight is capped at 1, so it covers
    # the ranks [1.5, 2.7] of [0.5, 3.7].
    expected = [0.32, 0.96, 1.0, 1.2, 1.68]
    for weights in [[1.0, 0.2, 2.0, 1.0], [1.0, 2.0, 0.2, 1.0]]:
        actual = calc_weighted_quantile([0.0, 1.0, 1.0, 2.0], weights, quantiles)
        assert_allclose(actual, expected)

    # Targets 1 and 1 + 1e-9 are not tied, so their order matters. The tie takes
    # the lower end of the heavier-first order and the upper end of the
    # heavier-last order.
    inputs = [0.0, 1.0, 1.0 + 1e-9, 2.0]
    heavier_first = calc_weighted_quantile(inputs, [1.0, 2.0, 0.2, 1.0], quantiles)
    heavier_last = calc_weighted_quantile(inputs, [1.0, 0.2, 2.0, 1.0], quantiles)
    assert_allclose(heavier_first[:2], expected[:2], atol=1e-8)
    assert_allclose(heavier_last[3:], expected[3:], atol=1e-8)

    # Growing one tied weight by 1e-9 barely moves the quantiles.
    actual = calc_weighted_quantile([0.0, 1.0, 1.0, 2.0], [0.4, 0.4, 0.4 + 1e-9, 0.4], quantiles)
    assert_allclose(actual, np.quantile([0.0, 1.0, 1.0, 2.0], quantiles), atol=1e-8)


@pytest.mark.parametrize("interpolation", ["linear", "lower", "higher", "midpoint", "nearest"])
def test_predict_tied_targets_row_order(interpolation):
    """Check that the row order of tied targets does not change the quantiles."""
    # One leaf with sample weights, where the two orders swap the tied rows.
    X = np.zeros((4, 1))
    y = np.array([0.0, 1.0, 1.0, 2.0])
    sample_weight = np.array([5.0, 1.0, 10.0, 5.0])
    preds = []
    for rows in [[0, 1, 2, 3], [0, 2, 1, 3]]:
        est = RandomForestQuantileRegressor(n_estimators=1, bootstrap=False, max_samples_leaf=None)
        est.fit(X[rows], y[rows], sample_weight=sample_weight[rows])
        quantiles = [0.1, 0.3, 0.75, 0.9]
        preds.append(est.predict(X[:1], quantiles, interpolation=interpolation))
    assert_allclose(*preds)

    # Weighted leaves without sample weights, with the rows reversed.
    X = np.arange(5.0)[:, None]
    y = np.array([2.0, 2.0, 0.0, 2.0, 1.0])
    preds = []
    for rows in [slice(None), slice(None, None, -1)]:
        est = ExtraTreesQuantileRegressor(
            n_estimators=3, max_samples_leaf=None, min_samples_leaf=2, random_state=5
        )
        est.fit(X[rows], y[rows])
        preds.append(est.predict(X, 0.5, weighted_leaves=True, interpolation=interpolation))
    assert_allclose(*preds)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("interpolation", INTERPOLATIONS)
def test_predict_weighted_matches_unweighted(name, interpolation):
    """Check that weighted and unweighted quantiles agree with count weights."""
    X, y = datasets.make_regression(n_samples=400, n_features=4, noise=10, random_state=2)
    est = FOREST_REGRESSORS[name](
        n_estimators=5, max_samples_leaf=None, min_samples_leaf=20, random_state=2
    )
    est.fit(X, y)
    X_test = np.random.default_rng(2).normal(size=(200, 4))

    # With leaf weights off, the weights are counts, so both must agree.
    quantiles = [0.0, 0.25, 0.5, 0.75, 1.0]
    kwargs = {"quantiles": quantiles, "interpolation": interpolation}
    assert_allclose(
        est.predict(X_test, weighted_quantile=True, **kwargs),
        est.predict(X_test, weighted_quantile=False, **kwargs),
    )


def test_calc_quantile_rank():
    """Check quantile rank calculations."""
    kinds = [b"rank", b"weak", b"strict", b"mean"]

    inputs = [
        [1],
        [2],
        [2, 3],
        [2, 3, 4],
        [1, 1, 1, 1, 1],
        [1, 2],
        [1, 2, 2, 2, 2, 2],
        [1, 2, 3],
        [1, 2, 3, 3, 3, 3, 3],
        [1, 1, 2],
        [15, 20, 35, 40, 50],
        [3, 20, 20, 1, 1, 1, 40],
    ]
    scores = np.array([0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5], dtype=np.float64)

    # Check that output for non-empty lists is equal to ``percentileofscore``.
    for kind in kinds:
        kwargs1 = {"kind": kind}
        kwargs2 = {"kind": kind.decode()}
        for i, s in zip(inputs, scores):
            actual = calc_quantile_rank(i, s, **kwargs1)
            expected = percentileofscore(i, s, **kwargs2) / 100.0
            assert_allclose(actual, expected)

    inputs = []
    scores = float(1)

    # Check that -1 is returned for empty list.
    actual = calc_quantile_rank(inputs, scores)
    expected = [-1]
    assert_array_equal(actual, expected)

    inputs = [2, 4, 3]
    scores = float(3)

    # Check that sorting is correctly applied.
    actual1 = calc_quantile_rank(inputs, scores, issorted=True)
    actual2 = calc_quantile_rank(inputs, scores, issorted=False)
    assert actual1 != actual2

    # Check error if invalid parameters.
    with pytest.raises(TypeError):
        calc_quantile_rank([1, 2], [1])
    with pytest.raises(TypeError):
        calc_quantile_rank([1, 2], float(1), kind=None)


def test_calc_weighted_quantile_rank():
    """Check weighted quantile rank calculations."""
    kinds = [b"rank", b"weak", b"strict", b"mean"]

    # Check that integer weights give the ranks of repeated inputs.
    rng = np.random.default_rng(0)
    for _ in range(200):
        inputs = rng.integers(0, 5, size=rng.integers(1, 8)).astype(np.float64)
        weights = rng.integers(0, 4, size=len(inputs)).astype(np.float64)
        weights[0] = max(weights[0], 1)  # a positive total weight
        repeated = np.repeat(inputs, weights.astype(int))
        score = float(rng.integers(-1, 6))
        for kind in kinds:
            actual = calc_weighted_quantile_rank(inputs, weights, score, kind=kind)
            expected = calc_quantile_rank(repeated, score, kind=kind)
            assert_allclose(actual, expected)

    # Check that matching inputs with a total weight below 1 give the "weak" rank.
    inputs = [1.0, 2.0, 3.0]
    weights = [0.2, 0.1, 0.7]
    expected = {b"rank": 0.3, b"weak": 0.3, b"strict": 0.2, b"mean": 0.25}
    for kind in kinds:
        assert_allclose(
            calc_weighted_quantile_rank(inputs, weights, 2.0, kind=kind), expected[kind]
        )
    assert_allclose(calc_weighted_quantile_rank(inputs, weights, 3.0, kind=b"rank"), 1.0)

    # Check that -1 is returned for empty inputs or zero total weight.
    assert calc_weighted_quantile_rank([], [], 1.0) == -1
    assert calc_weighted_quantile_rank([1.0, 2.0], [0.0, 0.0], 1.0) == -1


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
@pytest.mark.parametrize("interpolation", INVERTED_CDF_INTERPOLATIONS)
def test_predict_inverted_cdf_matches_numpy(name, max_samples_leaf, interpolation):
    """Check that inverted CDF quantiles match NumPy on the leaf samples."""
    X, y = datasets.make_regression(n_samples=200, n_features=3, noise=10, random_state=0)
    y = np.round(y / 10)  # ties
    X_test = np.random.default_rng(0).normal(size=(30, 3))
    quantiles = [0.0, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]

    est = FOREST_REGRESSORS[name](
        n_estimators=7,
        bootstrap=True,
        max_samples_leaf=max_samples_leaf,
        min_samples_leaf=3,
        random_state=0,
    )
    est.fit(X, y)

    # Get each tree's leaf samples for each test sample.
    y_train_leaves = np.asarray(est.forest_.y_train_leaves)[:, :, 0, :]
    y_train = np.asarray(est.forest_.y_train)[0]

    def get_leaf_samples(X_leaves, trees):
        leaf_samples = []
        for t in trees:
            indices = y_train_leaves[t, X_leaves[t]]
            leaf_samples.append(y_train[indices[indices > 0] - 1])
        return leaf_samples

    trees = range(est.n_estimators)
    X_test_leaves = est.apply(X_test)
    kwargs = {"quantiles": quantiles, "interpolation": interpolation}
    for weighted_quantile in [True, False]:
        y_pred = est.predict(X_test, weighted_quantile=weighted_quantile, **kwargs)
        for i in range(len(X_test)):
            leaf_samples = np.concatenate(get_leaf_samples(X_test_leaves[i], trees))
            expected = np.quantile(leaf_samples, quantiles, method=interpolation)
            assert_allclose(y_pred[i], expected, rtol=1e-12, atol=1e-12)

        if max_samples_leaf is None:  # quantiles calculated for each tree and averaged
            y_pred = est.predict(
                X_test,
                weighted_quantile=weighted_quantile,
                aggregate_leaves_first=False,
                **kwargs,
            )
            for i in range(len(X_test)):
                leaf_samples = get_leaf_samples(X_test_leaves[i], trees)
                expected = [np.quantile(v, quantiles, method=interpolation) for v in leaf_samples]
                assert_allclose(y_pred[i], np.mean(expected, axis=0), rtol=1e-12, atol=1e-12)

    # Check OOB predictions, from the trees that did not draw each sample.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # some samples have no OOB trees
        y_pred = est.predict(X, oob_score=True, **kwargs)
    X_leaves = est.apply(X)
    for i in range(0, len(X), 10):
        oob_trees = [t for t in trees if i not in est.estimators_samples_[t]]
        if oob_trees:
            leaf_samples = np.concatenate(get_leaf_samples(X_leaves[i], oob_trees))
            expected = np.quantile(leaf_samples, quantiles, method=interpolation)
            assert_allclose(y_pred[i], expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("name", FOREST_REGRESSORS)
@pytest.mark.parametrize("max_samples_leaf", [1, None])
def test_predict_default_interpolation(name, max_samples_leaf):
    """Check that quantiles default to the averaged inverted CDF."""
    X, y = datasets.make_regression(n_samples=200, n_features=2, noise=10, random_state=0)

    est = FOREST_REGRESSORS[name](
        n_estimators=10, bootstrap=True, max_samples_leaf=max_samples_leaf, random_state=0
    )
    est.fit(X, y)

    quantiles = [0.1, 0.5, 0.9]
    for kwargs in [
        {},
        {"weighted_quantile": False},
        {"aggregate_leaves_first": False},
        {"oob_score": True},
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # some samples have no OOB trees
            y_pred = est.predict(X, quantiles=quantiles, **kwargs)
            expected = est.predict(
                X, quantiles=quantiles, interpolation="averaged_inverted_cdf", **kwargs
            )
            assert_array_equal(y_pred, expected)

            # Without sample weights, the medians are the usual medians, as
            # with linear interpolation.
            y_pred_linear = est.predict(X, quantiles=0.5, interpolation="linear", **kwargs)
            assert_allclose(y_pred[:, 1], y_pred_linear)


@pytest.mark.parametrize("interpolation", INVERTED_CDF_INTERPOLATIONS)
def test_calc_weighted_quantile_inverted_cdf_last_positive_weight(interpolation):
    """The maximum must include a positive weight too small to change the total."""
    inputs = [1.0, 10.0, 100.0, 1000.0]
    weights = [1.0, 1.0, np.finfo(float).eps, 0.0]
    quantiles = [1.0, 0.0, 0.25, 1.0]
    actual = calc_weighted_quantile(inputs, weights, quantiles, interpolation.encode())
    assert_array_equal(actual, [100.0, 1.0, 1.0, 100.0])


@pytest.mark.parametrize("interpolation", INVERTED_CDF_INTERPOLATIONS)
def test_calc_weighted_quantile_inverted_cdf_scale(interpolation):
    """Check that inverted CDF quantiles depend only on the relative weights."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 15))
        inputs = np.sort(rng.integers(0, 5, size=n).astype(float))
        weights = rng.integers(0, 4, size=n).astype(float)
        weights[rng.integers(n)] += 1
        total = int(weights.sum())
        quantiles = [0.0, 1.0] + list(rng.integers(0, total + 1, size=4) / total)

        # Rescaling the weights by a power of two, which is exact, gives the
        # same quantiles, even at exact fractions of the total weight.
        expected = calc_weighted_quantile(inputs, weights, quantiles, interpolation.encode())
        for scale in [0.25, 4.0]:
            actual = calc_weighted_quantile(
                inputs, scale * weights, quantiles, interpolation.encode()
            )
            assert_array_equal(actual, expected)

        # Other rescaling gives the same quantiles away from exact fractions,
        # where rounding the fraction can move it across a sample.
        quantiles = list(rng.random(4))
        expected = calc_weighted_quantile(inputs, weights, quantiles, interpolation.encode())
        actual = calc_weighted_quantile(inputs, 0.3 * weights, quantiles, interpolation.encode())
        assert_array_equal(actual, expected)


@pytest.mark.parametrize("interpolation", INVERTED_CDF_INTERPOLATIONS)
def test_calc_weighted_quantile_matches_sklearn(interpolation):
    """Check that inverted CDF quantiles match scikit-learn's weighted percentiles."""
    from sklearn.utils.stats import _weighted_percentile

    rng = np.random.default_rng(0)
    for _ in range(300):
        n = int(rng.integers(1, 15))
        inputs = rng.normal(size=n).round(1)  # ties
        weights = rng.uniform(0, 2, size=n)
        weights[rng.random(n) < 0.2] = 0
        weights[rng.integers(n)] += 0.5
        quantiles = [0.0, 1.0] + list(rng.random(4))

        actual = calc_weighted_quantile(inputs, weights, quantiles, interpolation.encode())
        average = interpolation == "averaged_inverted_cdf"
        expected = [
            _weighted_percentile(inputs, weights, 100 * q, average=average) for q in quantiles
        ]
        assert_allclose(actual, expected)
