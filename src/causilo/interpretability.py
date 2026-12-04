"""Shapley value explanations for fitted Causilo estimators.

Two feature-removal games are supported:

``"missing"``
    The fitted context is kept and removed features are set to NaN in the explained
    rows, so the model's native missing-value handling absorbs them. One fit, one
    prediction per coalition; combine with ``use_kv_cache=True`` for repeated use.

``"recontextualize"``
    Remove-and-recontextualize (Rundel et al., 2024): for each coalition a fresh
    context is fitted on only the coalition's columns and the explained rows are
    predicted from it. Coalitions are fitted together with ``fit_batched``. The
    empty coalition predicts the context's target mean (regression) or class
    frequencies (classification).

Values are exact for up to ``max_exact_features`` features and are otherwise
estimated by antithetic permutation sampling. In both cases
``base_values + values.sum(axis=1)`` equals the prediction with every feature present.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier

REMOVALS = ("missing", "recontextualize")


@dataclass
class ShapleyExplanation:
    """Per-row feature attributions.

    values has shape (rows, features) for regression and (rows, features, classes)
    for classification; base_values has shape (rows,) or (rows, classes).
    """

    values: np.ndarray
    base_values: np.ndarray
    data: object
    feature_names: list[str]
    classes: np.ndarray | None
    exact: bool

    def to_shap(self, class_index: int | None = None):
        """Wrap the values in a ``shap.Explanation`` for SHAP's plotting functions."""
        import shap

        values, base_values = self.values, self.base_values
        if self.classes is not None:
            if class_index is None:
                raise ValueError("Select class_index for a classification explanation")
            values, base_values = values[..., class_index], base_values[..., class_index]
        data = self.data.to_numpy() if isinstance(self.data, pd.DataFrame) else np.asarray(self.data)
        return shap.Explanation(
            values=values, base_values=base_values, data=data, feature_names=self.feature_names,
        )


def shapley_values(
    estimator,
    X,
    *,
    removal: str = "missing",
    X_context=None,
    y_context=None,
    max_exact_features: int = 10,
    n_permutations: int = 64,
    batch_size: int = 32,
    random_state: int | None = 0,
) -> ShapleyExplanation:
    """Attribute each prediction for the rows in X to its features.

    Parameters
    ----------
    estimator : CausiloClassifier or CausiloRegressor
        For ``removal="missing"``, an estimator fitted with ``fit``. For
        ``"recontextualize"``, any estimator; its parameters are cloned and the clone
        is fitted on column subsets of X_context and y_context.
    X : array-like of shape (rows, features)
        Rows to explain, with the same columns as the context.
    removal : {"missing", "recontextualize"}, default="missing"
        How a feature outside a coalition is removed; see the module docstring.
    X_context, y_context : array-like, default=None
        The labeled context, required by ``"recontextualize"``.
    max_exact_features : int, default=10
        Enumerate all 2**features coalitions up to this width; sample permutations above it.
    n_permutations : int, default=64
        Permutations for the sampled estimate, rounded up to an even number for
        antithetic pairs. Ignored when values are exact.
    batch_size : int, default=32
        Coalitions evaluated per prediction call.
    random_state : int or None, default=0
        Seed for permutation sampling.
    """
    if removal not in REMOVALS:
        raise ValueError(f"removal must be one of {REMOVALS}")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    table = as_table(X)
    n_features = table.shape[1]
    if n_features < 1 or len(table) < 1:
        raise ValueError("X must contain at least one row and one feature")
    names = [str(name) for name in table.columns] if isinstance(table, pd.DataFrame) else [
        f"x{index}" for index in range(n_features)
    ]

    if removal == "missing":
        game = MissingGame(estimator, table)
    else:
        if X_context is None or y_context is None:
            raise ValueError("removal='recontextualize' requires X_context and y_context")
        game = RecontextGame(estimator, table, as_table(X_context), np.asarray(y_context))

    exact = n_features <= max_exact_features
    if exact:
        values, base = exact_shapley(game, n_features, batch_size)
    else:
        values, base = sampled_shapley(game, n_features, n_permutations, batch_size, random_state)
    if game.classes is None:
        values, base = values[..., 0], base[..., 0]
    return ShapleyExplanation(values, base, X, names, game.classes, exact)


def as_table(X):
    if isinstance(X, pd.DataFrame):
        return X
    array = np.asarray(X)
    if array.ndim != 2:
        raise ValueError("Expected a two-dimensional table")
    return array


def take_columns(table, columns):
    return table.iloc[:, columns] if isinstance(table, pd.DataFrame) else table[:, columns]


class MissingGame:
    """Coalition value: predictions with features outside the coalition set to NaN."""

    def __init__(self, estimator, table):
        self.estimator = estimator
        self.table = table
        self.classes = getattr(estimator, "classes_", None) if is_classifier(estimator) else None
        if isinstance(table, pd.DataFrame):
            self.masked = table.copy()
        else:
            kind = table.dtype.kind
            self.masked = table.astype(np.float64 if kind in "biuf" else object, copy=True)

    def predict(self, X):
        if self.classes is not None:
            return self.estimator.predict_proba(X)
        return np.asarray(self.estimator.predict(X))[:, None]

    def __call__(self, coalitions):
        """Return (coalitions, rows, outputs) for boolean coalition rows."""
        rows = len(self.table)
        stacked = []
        for coalition in coalitions:
            query = self.masked.copy()
            removed = np.flatnonzero(~coalition)
            if isinstance(query, pd.DataFrame):
                for position in removed:
                    query.iloc[:, position] = np.nan
            else:
                query[:, removed] = np.nan
            stacked.append(query)
        joined = pd.concat(stacked, ignore_index=True) if isinstance(self.table, pd.DataFrame) else np.vstack(
            stacked
        )
        return self.predict(joined).reshape(len(coalitions), rows, -1)


class RecontextGame:
    """Coalition value: predictions from a context fitted on the coalition's columns only."""

    def __init__(self, estimator, table, context, targets):
        if context.shape[1] != table.shape[1]:
            raise ValueError("X and X_context must have the same columns")
        if len(context) != len(targets):
            raise ValueError("X_context and y_context must have the same number of rows")
        self.estimator = clone(estimator)
        self.table, self.context, self.targets = table, context, targets
        if is_classifier(estimator):
            self.classes, counts = np.unique(targets, return_counts=True)
            self.empty = counts / counts.sum()
        else:
            self.classes = None
            self.empty = np.array([np.mean(targets.astype(np.float64))])

    def __call__(self, coalitions):
        values = np.empty((len(coalitions), len(self.table), len(self.empty)))
        tables, queries, slots = {}, {}, {}
        for slot, coalition in enumerate(coalitions):
            columns = np.flatnonzero(coalition)
            if not columns.size:
                values[slot] = self.empty
                continue
            key = "c" + "".join("1" if present else "0" for present in coalition)
            tables[key] = (take_columns(self.context, columns), self.targets)
            queries[key] = take_columns(self.table, columns)
            slots[key] = slot
        if not tables:
            return values
        self.estimator.fit_batched(tables)
        if self.classes is not None:
            predictions = self.estimator.predict_proba_batched(queries)
            for key, prediction in predictions.items():
                order = np.searchsorted(self.classes, self.estimator.classes_batched_[key])
                values[slots[key]] = 0.0
                values[slots[key]][:, order] = prediction
        else:
            for key, prediction in self.estimator.predict_batched(queries).items():
                values[slots[key]] = np.asarray(prediction)[:, None]
        return values


def evaluate(game, coalitions, batch_size):
    return np.concatenate([
        game(coalitions[start:start + batch_size]) for start in range(0, len(coalitions), batch_size)
    ])


def exact_shapley(game, n_features, batch_size):
    """Enumerate every coalition and apply the Shapley weights."""
    codes = np.arange(2 ** n_features)
    coalitions = ((codes[:, None] >> np.arange(n_features)) & 1).astype(bool)
    payoffs = evaluate(game, coalitions, batch_size)
    sizes = coalitions.sum(axis=1)
    weights = np.array([
        factorial(size) * factorial(n_features - size - 1) / factorial(n_features)
        for size in range(n_features)
    ])
    values = np.zeros((payoffs.shape[1], n_features, payoffs.shape[2]))
    for feature in range(n_features):
        without = codes[~coalitions[:, feature]]
        gains = payoffs[without | (1 << feature)] - payoffs[without]
        values[:, feature] = np.tensordot(weights[sizes[without]], gains, axes=1)
    return values, payoffs[0]


def sampled_shapley(game, n_features, n_permutations, batch_size, random_state):
    """Average marginal contributions over antithetic permutation pairs."""
    if isinstance(n_permutations, bool) or not isinstance(n_permutations, int) or n_permutations < 1:
        raise ValueError("n_permutations must be a positive integer")
    rng = np.random.default_rng(random_state)
    pairs = (n_permutations + 1) // 2
    orders = []
    for _ in range(pairs):
        order = rng.permutation(n_features)
        orders.extend((order, order[::-1]))
    coalitions, index = [], {}
    paths = []
    for order in orders:
        present = np.zeros(n_features, dtype=bool)
        path = []
        for step in range(n_features + 1):
            if step:
                present[order[step - 1]] = True
            key = present.tobytes()
            if key not in index:
                index[key] = len(coalitions)
                coalitions.append(present.copy())
            path.append(index[key])
        paths.append(path)
    payoffs = evaluate(game, np.array(coalitions), batch_size)
    values = np.zeros((payoffs.shape[1], n_features, payoffs.shape[2]))
    for order, path in zip(orders, paths):
        for step, feature in enumerate(order):
            values[:, feature] += payoffs[path[step + 1]] - payoffs[path[step]]
    values /= len(orders)
    return values, payoffs[paths[0][0]]
