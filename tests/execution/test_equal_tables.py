"""Causilo 1.5 cross-table execution through the public API."""

import numpy as np
import pytest
import torch

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.runner import ModelRunner


def record_forwards(monkeypatch, fail_above=None):
    calls = []
    original = ModelRunner.predict

    def observe(self, table, targets, **kwargs):
        calls.append((table.shape, targets.clone()))
        if fail_above and len(table) > fail_above:
            raise torch.cuda.OutOfMemoryError("injected allocation failure")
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
