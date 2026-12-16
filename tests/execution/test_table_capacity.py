"""Cross-table capacity and recovery for complete default ensembles."""

import numpy as np
import pytest
import torch

from causilo import CausiloRegressor
from causilo.v1_5.execution.direct import EnsembleRunner
from causilo.v1_5.execution.runner import ModelRunner


@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("oom", [False, True])
def test_two_default_regressors_preserve_all_members(checkpoint15, mixed_data, monkeypatch, cache, oom):
    x, q = mixed_data
    train = {"first": (x, np.arange(len(x))), "other": (x.iloc[2:], np.arange(len(x) - 2) * -3.0)}
    queries = {"other": q, "first": q.iloc[1:]}
    options = dict(device="cpu", checkpoint_path=checkpoint15("regression"), use_kv_cache=cache)
    fitted = CausiloRegressor(**options).fit_batched(train)
    expected = {k: CausiloRegressor(**options).fit(*train[k]).predict(v) for k, v in queries.items()}
    # Exercise a large CUDA-style group with small host tensors in CPU CI.
    monkeypatch.setattr(EnsembleRunner, "member_capacity", lambda *args: 16)
    packed, completed = [], []
    original_packed = ModelRunner.predict_padded
    original_encode = ModelRunner._encode_rows

    def observe(self, table, targets, **kwargs):
        packed.append((len(table), kwargs["lengths"][1]))
        if oom:
            raise torch.cuda.OutOfMemoryError("injected failure at 16 members")
        return original_packed(self, table, targets, **kwargs)

    def encode(self, features, *args, **kwargs):
        completed.append(len(features))
        return original_encode(self, features, *args, **kwargs)

    monkeypatch.setattr(ModelRunner, "predict_padded", observe)
    monkeypatch.setattr(ModelRunner, "_encode_rows", encode)
    actual = fitted.predict_batched(queries)
    assert packed == [(16, (len(x) - 2,) * 8 + (len(x),) * 8)]
    assert completed == ([8, 8] if oom else [16])
    assert list(actual) == list(queries)
    for key in queries:
        np.testing.assert_allclose(actual[key], expected[key], atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize(
    "context,width,queries,cached,different_lengths,expected",
    [
        (256, 10, 72, False, True, 16),
        (1000, 11, 72, False, True, 8),
        (2700, 11, 72, False, True, 4),
        (5200, 11, 72, False, True, 4),
        (1000, 128, 64, False, False, 4),
        (9800, 11, 72, False, True, 1),
        (9800, 11, 72, False, False, 4),
        (1000, 11, 72, True, True, 16),
        (9800, 11, 72, True, True, 8),
        (1000, 11, 2000, True, True, 4),
    ],
)
def test_cuda_packed_limits(context, width, queries, cached, different_lengths, expected):
    from causilo.v1_5.execution.batched import Shape, _cuda_member_limit

    assert _cuda_member_limit(Shape(context, width, queries), cached, different_lengths) == expected


@pytest.mark.parametrize("cached", [False, True])
def test_cuda_budget_can_veto_a_large_group(checkpoint15, mixed_data, monkeypatch, cached):
    from causilo.v1_5.execution import batched

    x, _ = mixed_data
    fitted = CausiloRegressor(
        device="cpu",
        checkpoint_path=checkpoint15("regression"),
        use_kv_cache=cached,
    ).fit_batched({"a": (x, np.arange(len(x)))})
    state = fitted._engine.batch_states["a"]
    runner = state.runner
    monkeypatch.setattr(runner, "device", torch.device("cuda"))
    monkeypatch.setattr(batched, "estimate_table_workspace_bytes", lambda *args: 1000)
    monkeypatch.setattr(batched, "cache_sizes", lambda *args, **kwargs: (150, 300, 50))
    shape = batched.Shape(256, 9, 64)
    per_member = 1000 + (500 if cached else 0) + 8 * 64 * 999 * 4

    monkeypatch.setattr(runner, "_working_memory", lambda: per_member * 16 - 1)
    assert batched._capacity(state, shape, 999) == 1
    monkeypatch.setattr(runner, "_working_memory", lambda: per_member * 16)
    assert batched._capacity(state, shape, 999) == 2
    monkeypatch.setattr(batched, "available_bytes", lambda device: 1)
    assert batched._capacity(state, shape, 999) == 1
