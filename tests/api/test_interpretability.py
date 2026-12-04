import numpy as np
import pandas as pd
import pytest

from causilo import CausiloClassifier, CausiloRegressor
from causilo.interpretability import exact_shapley, sampled_shapley, shapley_values


class AdditiveGame:
    """v(S) = sum of weights in S plus a pairwise bonus when features 0 and 1 are both present."""

    classes = None

    def __init__(self, weights, bonus=0.0):
        self.weights, self.bonus = np.asarray(weights, dtype=float), bonus

    def __call__(self, coalitions):
        coalitions = np.asarray(coalitions, dtype=bool)
        payoff = coalitions @ self.weights + self.bonus * (coalitions[:, 0] & coalitions[:, 1])
        return payoff[:, None, None]


def test_exact_shapley_recovers_additive_weights_and_splits_interactions():
    values, base = exact_shapley(AdditiveGame([1.0, -2.0, 0.5], bonus=3.0), 3, batch_size=3)
    np.testing.assert_allclose(values[0, :, 0], [2.5, -0.5, 0.5])
    assert base[0, 0] == 0.0


def test_sampled_shapley_is_exact_for_additive_games():
    values, _ = sampled_shapley(AdditiveGame([1.0, -2.0, 0.5, 4.0]), 4, 6, batch_size=5, random_state=3)
    np.testing.assert_allclose(values[0, :, 0], [1.0, -2.0, 0.5, 4.0])


def context(task):
    rng = np.random.default_rng(5)
    table = pd.DataFrame(rng.normal(size=(40, 4)), columns=list("abcd"))
    table.loc[::5, "c"] = np.nan
    target = (table["a"] > 0).astype(int) if task == "classification" else 2 * table["a"] - table["b"]
    return table, target.to_numpy()


def estimator(task, checkpoint15, **options):
    constructor = CausiloClassifier if task == "classification" else CausiloRegressor
    return constructor(1, device="cpu", checkpoint_path=checkpoint15(task), **options)


def full_prediction(model, query):
    if isinstance(model, CausiloClassifier):
        return model.predict_proba(query)
    return model.predict(query)


@pytest.mark.parametrize("task", ["classification", "regression"])
@pytest.mark.parametrize("exact", [True, False])
def test_missing_removal_is_efficient(task, exact, checkpoint15, batch_runtime):
    table, target = context(task)
    model = estimator(task, checkpoint15).fit(table, target)
    query = table.iloc[:3]
    result = shapley_values(model, query, max_exact_features=4 if exact else 2, n_permutations=4)

    expected_shape = (3, 4, 2) if task == "classification" else (3, 4)
    assert result.values.shape == expected_shape and result.exact is exact
    assert result.feature_names == list("abcd")
    np.testing.assert_allclose(
        result.base_values + result.values.sum(axis=1), full_prediction(model, query), atol=1e-5,
    )


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_recontextualized_values_sum_to_full_context_prediction(task, checkpoint15, batch_runtime):
    table, target = context(task)
    model = estimator(task, checkpoint15)
    query = table.iloc[:2]
    result = shapley_values(model, query, removal="recontextualize", X_context=table, y_context=target)

    full = full_prediction(estimator(task, checkpoint15).fit(table, target), query)
    np.testing.assert_allclose(result.base_values + result.values.sum(axis=1), full, atol=1e-5)
    empty = np.bincount(target) / len(target) if task == "classification" else target.mean()
    np.testing.assert_allclose(result.base_values, np.broadcast_to(empty, result.base_values.shape))


def test_numpy_input_uses_positional_feature_names(checkpoint15, batch_runtime):
    table, target = context("regression")
    model = estimator("regression", checkpoint15).fit(table.to_numpy(), target)
    result = shapley_values(model, table.to_numpy()[:2])
    assert result.feature_names == ["x0", "x1", "x2", "x3"]


@pytest.mark.parametrize("options,error", [
    ({"removal": "impute"}, "removal must be"),
    ({"removal": "recontextualize"}, "requires X_context"),
    ({"batch_size": 0}, "batch_size"),
])
def test_rejects_invalid_options(options, error):
    with pytest.raises(ValueError, match=error):
        shapley_values(CausiloRegressor(), np.zeros((1, 2)), **options)
