"""Cross-table capacity and recovery for complete default ensembles."""

from types import SimpleNamespace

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


def _schedule(monkeypatch, sizes, *, members=1, cached=False, budget=10**9, chunk=1000, reverse=False):
    from causilo.v1_5.execution import batched

    head = SimpleNamespace(output=SimpleNamespace(out_features=3))
    runner = SimpleNamespace(
        device=torch.device("cuda"),
        model=SimpleNamespace(prediction=SimpleNamespace(head=head)),
        query_batch_size=lambda *args, **kwargs: chunk,
        _working_memory=lambda: budget,
    )
    dataset = SimpleNamespace(ensemble=SimpleNamespace(feature_signs=range(members)))
    state = SimpleNamespace(dataset=dataset, runner=runner, caches=object() if cached else None)
    plan = SimpleNamespace(output_width=3, member_levels=None)
    shapes = {i: batched.Shape(*size) for i, size in enumerate(sizes)}
    states = dict.fromkeys(shapes, state)
    monkeypatch.setattr(
        batched, "estimate_table_workspace_bytes", lambda _, shape, device: shape[1] * shape[2]
    )
    monkeypatch.setattr(batched, "cache_sizes", lambda *args, **kwargs: (100,))
    monkeypatch.setattr(batched, "available_bytes", lambda device: 10**9)
    keys = list(reversed(shapes)) if reverse else list(shapes)
    groups = list(batched._groups(keys, states, shapes, plan))
    assert sorted(k for group in groups for k in group) == list(shapes)
    return groups


@pytest.mark.parametrize("reverse", [False, True])
def test_long_pairs_on_full_request(monkeypatch, reverse):
    sizes = [(1000 + 9000 * i // 99, 9 + i % 3, 64 + i % 13) for i in range(100)]
    groups = _schedule(monkeypatch, sizes, reverse=reverse)
    assert groups[:14] == [list(range(5))] + [list(range(i, i + 4)) for i in range(5, 57, 4)]
    assert len(groups) == 36
    for group in groups[14:]:
        assert group == [99] or (len(group) == 2 and group[1] == group[0] + 3)


def test_long_pairs_preserve_matching_lengths_and_other_paths(monkeypatch):
    sizes = [(7050, 10, 64), (7200, 10, 64), (7050, 11, 64), (7300, 10, 64)]
    assert _schedule(monkeypatch, sizes) == [[0, 2], [1, 3]]
    assert _schedule(monkeypatch, sizes, cached=True) == [[0, 2, 1, 3]]
    assert _schedule(monkeypatch, sizes, members=2) == [[0, 2], [1], [3]]


@pytest.mark.parametrize(
    "other",
    [(7100, 11, 64), (7351, 10, 64), (10001, 10, 64), (7100, 10, 129)],
)
def test_long_pairs_reject_width_spread_or_large_query(monkeypatch, other):
    first = 9900 if other[0] > 10000 else 7000
    assert all(len(g) == 1 for g in _schedule(monkeypatch, [(first, 10, 64), other]))


def test_long_pairs_respect_padded_budget_and_chunk_limits(monkeypatch):
    sizes = [(7000, 10, 100), (7350, 10, 64)]
    required = 2 * ((7350 + 100) * 10 + 8 * 100 * 3 * 4)
    assert _schedule(monkeypatch, sizes, budget=required) == [[0, 1]]
    assert _schedule(monkeypatch, sizes, budget=required - 1) == [[0], [1]]
    assert _schedule(monkeypatch, sizes, chunk=80) == [[0], [1]]
    assert _schedule(monkeypatch, [(7000, 64, 64), (7050, 64, 64)]) == [[0], [1]]
