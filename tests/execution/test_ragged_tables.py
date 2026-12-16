"""Cross-table padding must be invisible to all valid queries."""

import numpy as np
import pytest

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.chunks import ChunkPlan
from causilo.v1_5.execution.runner import ModelRunner


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ragged_forward(checkpoint15, mixed_data, monkeypatch, task, tiled, cache):
    x, q = mixed_data
    y = np.arange(len(x))
    clf = task == "classification"
    cls = CausiloClassifier if clf else CausiloRegressor
    options = dict(checkpoint_path=checkpoint15(task), device="cpu", n_estimators=2, use_kv_cache=cache)
    train = {
        "long": (x, y % 3 if clf else y),
        "short": (x.iloc[:-4].drop(columns="b"), y[:-4] % 2 if clf else y[:-4] * -1.5),
    }
    queries = {"short": q.drop(columns="b"), "long": q.iloc[:-3]}
    kw = {} if clf else dict(output_type="quantiles", quantiles=[0.1, 0.4, 0.9])
    expected = {}
    for key, pair in train.items():
        fitted = cls(**options).fit(*pair)
        expected[key] = fitted.predict_proba(queries[key]) if clf else fitted.predict(queries[key], **kw)
    model = cls(**options).fit_batched(train)
    if tiled:
        choose = ChunkPlan.choose

        def limited(*args, **kwargs):
            plan = choose(*args, **kwargs)
            plan.limit = min(plan.limit, 3 if len(args) and args[0] < 100 else 37)
            return plan

        monkeypatch.setattr(ChunkPlan, "choose", staticmethod(limited))
    calls = []
    original = ModelRunner._encode_rows

    def observe(self, features, *args, **kwargs):
        calls.append(features.shape)
        return original(self, features, *args, **kwargs)

    monkeypatch.setattr(ModelRunner, "_encode_rows", observe)
    predict = model.predict_proba_batched if clf else model.predict_batched
    request = {k: dict(X=v, **kw) for k, v in queries.items()}
    for order in (request, dict(reversed(request.items()))):
        calls.clear()
        result = predict(order)
        assert list(result) == list(order)
        assert len(calls) == 1 and calls[0][0] == 4
        assert calls[0][2] == len(q) + (0 if cache else len(x))
        for k in queries:
            np.testing.assert_allclose(result[k], expected[k], atol=2e-5, rtol=2e-5)
