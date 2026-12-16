"""Causilo 1.5 cross-table execution through the public API."""

import numpy as np
import pytest
import torch

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.runner import ModelRunner


def record_forwards(monkeypatch):
    calls = []
    original = ModelRunner.predict

    def observe(self, table, targets, **kwargs):
        calls.append((table.shape, targets.clone()))
        return original(self, table, targets, **kwargs)

    monkeypatch.setattr(ModelRunner, "predict", observe)
    return calls


@pytest.mark.parametrize("members", [1, 2, 4])
@pytest.mark.parametrize("retain", [False, True])
def test_classifier_shares_a_forward_and_preserves_order(
    checkpoint15, mixed_data, monkeypatch, members, retain
):
    x, q = mixed_data
    options = dict(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=members,
        device="cpu",
        retain_preprocessing=retain,
    )
    train = {
        "a": (x, np.arange(len(x)) % 3),
        "b": (x.assign(a=-x.a), np.array(["r", "q", "p"])[np.arange(len(x)) % 3]),
    }
    queries = {"b": q.assign(a=-q.a), "a": q}
    expected = {k: CausiloClassifier(**options).fit(*train[k]).predict_proba(v) for k, v in queries.items()}
    model = CausiloClassifier(**options).fit_batched(train)
    calls = record_forwards(monkeypatch)
    result = model.predict_proba_batched(queries)
    assert list(result) == ["b", "a"]
    assert len(calls) == 1
    shape, targets = calls[0]
    assert shape[:2] == (2 * members, len(x) + len(q))
    for key, part in zip(queries, targets.chunk(2), strict=True):
        dataset = model._engine.batch_states[key].dataset
        np.testing.assert_array_equal(part, dataset.targets_for(slice(None)))
        np.testing.assert_allclose(result[key], expected[key], atol=2e-5, rtol=2e-5)
    changed = model.predict_proba_batched({"a": q, "b": q.assign(a=1000.0)})
    np.testing.assert_allclose(result["a"], changed["a"], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("members", [1, 4])
@pytest.mark.parametrize("output", ["mean", "median", "quantiles", "raw"])
def test_regression_reduces_each_table_in_its_own_units(
    checkpoint15, mixed_data, monkeypatch, members, output
):
    x, q = mixed_data
    options = dict(checkpoint_path=checkpoint15("regression"), n_estimators=members, device="cpu")
    train = {"x": (x, np.arange(len(x))), "y": (x, 800 - 7 * np.arange(len(x)))}
    kw = {"output_type": output}
    if output == "quantiles":
        kw["quantiles"] = [0.1, 0.4, 0.95]
    expected = {k: CausiloRegressor(**options).fit(*pair).predict(q, **kw) for k, pair in train.items()}
    model = CausiloRegressor(**options).fit_batched(train)
    calls = record_forwards(monkeypatch)
    result = model.predict_batched({k: {"X": q, **kw} for k in train})
    assert [shape[0] for shape, _ in calls] == [2 * members]
    for key in train:
        np.testing.assert_allclose(result[key], expected[key], rtol=2e-5, atol=2e-5)


@pytest.mark.parametrize("cache", [False, True])
def test_interleaved_shapes_and_class_counts(checkpoint15, mixed_data, monkeypatch, cache):
    x, q = mixed_data
    y = np.arange(len(x))
    train = {
        "first": (x, y % 2),
        "short": (x.iloc[:-1], y[:-1] % 2),
        "classes": (x, y % 3),
        "columns": (x.drop(columns="b"), y % 2),
        "queries": (x, y % 2),
        "last": (x, (y + 1) % 2),
    }
    model = CausiloClassifier(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=1,
        device="cpu",
        use_kv_cache=cache,
    ).fit_batched(train)
    queries = dict.fromkeys(train, q)
    queries.update(columns=q.drop(columns="b"), queries=q.iloc[:-1])
    expected = {k: model.predict_proba_batched({k: v})[k] for k, v in queries.items()}
    batches = []
    original = ModelRunner._encode_rows

    def observe(self, features, *args, **kwargs):
        batches.append(len(features))
        return original(self, features, *args, **kwargs)

    monkeypatch.setattr(ModelRunner, "_encode_rows", observe)
    actual = model.predict_proba_batched(queries)
    assert list(actual) == list(queries)
    # Three same-shape tables (including both class counts) and three ragged ones.
    assert batches == [3, 3]
    for key in train:
        np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=2e-5)


def test_separate_regression_levels_and_heads(checkpoint15, mixed_data, monkeypatch):
    x, q = mixed_data
    train = {str(k): (x, np.arange(len(x)) * (k + 1)) for k in range(4)}
    model = CausiloRegressor(
        checkpoint_path=checkpoint15("regression"),
        n_estimators=2,
        device="cpu",
    ).fit_batched(train)
    queries = {
        "0": dict(X=q, output_type="quantiles", quantiles=[0.1, 0.8]),
        "1": dict(X=q, output_type="quantiles", quantiles=[0.2, 0.9]),
        "2": dict(X=q, output_type="mean"),
        "3": dict(X=q, output_type="quantiles", quantiles=[0.1, 0.8]),
    }
    expected = {k: model.predict_batched({k: v})[k] for k, v in queries.items()}
    calls = record_forwards(monkeypatch)
    actual = model.predict_batched(queries)
    assert [shape[0] for shape, _ in calls] == [4, 2, 2]
    for key in queries:
        np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=2e-5)


def test_oom_retries_same_tables_members_and_queries(checkpoint15, mixed_data, monkeypatch):
    x, q = mixed_data
    train = {str(k): (x, (np.arange(len(x)) + k) % 3) for k in range(4)}
    model = CausiloClassifier(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=2,
        device="cpu",
    ).fit_batched(train)
    expected = {k: model.predict_proba_batched({k: q})[k] for k in train}
    attempts = []
    original = ModelRunner.predict

    def limited(self, table, targets, **kwargs):
        attempts.append((len(table), table.shape[1] - len(x)))
        assert targets.shape[1] == len(x)
        if len(table) > 1 or table.shape[1] > len(x) + len(q) // 2:
            raise torch.cuda.OutOfMemoryError("injected allocation failure")
        return original(self, table, targets, **kwargs)

    monkeypatch.setattr(ModelRunner, "predict", limited)
    actual = model.predict_proba_batched(dict.fromkeys(train, q))
    assert attempts[:4] == [(n, len(q)) for n in (8, 4, 2, 1)]
    for key in train:
        np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("reason", ["chunk", "capacity", "sampled", "ecoc"])
def test_ineligible_tables_stay_on_existing_path(checkpoint15, mixed_data, monkeypatch, reason):
    from causilo.v1_5.execution.direct import EnsembleRunner

    x, q = mixed_data
    classes = 13 if reason == "ecoc" else 3
    kwargs = {"max_context": 12} if reason == "sampled" else {}
    train = {str(k): (x, (np.arange(len(x)) + k) % classes) for k in range(2)}
    model = CausiloClassifier(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=2,
        device="cpu",
        **kwargs,
    ).fit_batched(train)
    expected = {k: model.predict_proba_batched({k: q})[k] for k in train}
    if reason == "chunk":
        monkeypatch.setattr(EnsembleRunner, "query_batch_size", lambda *args, **kwargs: 3)
    if reason == "capacity":
        monkeypatch.setattr(EnsembleRunner, "member_capacity", lambda *args: 2)

    def unexpected(*args, **kwargs):
        pytest.fail(f"packed incompatible {reason} tables")

    monkeypatch.setattr(EnsembleRunner, "predict_packed", unexpected)
    actual = model.predict_proba_batched(dict.fromkeys(train, q))
    for key in train:
        np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=2e-5)


def test_unrelated_runner_error_is_not_retried(checkpoint15, mixed_data, monkeypatch):
    x, q = mixed_data
    train = dict.fromkeys(["a", "b"], (x, np.arange(len(x)) % 2))
    model = CausiloClassifier(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=1,
        device="cpu",
    ).fit_batched(train)
    attempts = []

    def fail(self, table, targets, **kwargs):
        attempts.append(len(table))
        raise RuntimeError("invalid kernel")

    monkeypatch.setattr(ModelRunner, "predict", fail)
    with pytest.raises(RuntimeError, match="invalid kernel"):
        model.predict_proba_batched(dict.fromkeys(train, q))
    assert attempts == [2]


def test_regression_bucket_requires_compatible_output_plans(checkpoint15, mixed_data):
    from dataclasses import replace

    from causilo.v1_5.execution.batched import _bucket

    x, _ = mixed_data
    fitted = CausiloRegressor(
        checkpoint_path=checkpoint15("regression"), device="cpu", n_estimators=2,
    ).fit_batched({"table": (x, np.arange(len(x)))})
    state = fitted._engine.batch_states["table"]
    data = state.dataset
    levels = np.array([0.1, 0.4])
    signature = _bucket(state, "quantiles", levels)
    assert signature is not None
    positive = replace(data.ensemble, target_signs=np.ones(2))
    for other in (replace(data, ensemble=positive), replace(data, target_limits=(0, len(x)))):
        assert _bucket(replace(state, dataset=other), "quantiles", levels) != signature
