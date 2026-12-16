"""Cross-table padding must be invisible to all valid queries."""

import numpy as np
import pytest
import torch

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.chunks import ChunkPlan
from causilo.v1_5.execution.runner import ModelRunner


@pytest.mark.parametrize("device", [
    "cpu",
    pytest.param("cuda", marks=[
        pytest.mark.pretrained,
        pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA"),
    ]),
])
@pytest.mark.parametrize("cache", [False, True])
@pytest.mark.parametrize("tiled", [False, True])
@pytest.mark.parametrize("task", ["classification", "regression"])
def test_ragged_forward(checkpoint15, mixed_data, monkeypatch, task, tiled, cache, device):
    x, q = mixed_data
    y = np.arange(len(x))
    clf = task == "classification"
    cls = CausiloClassifier if clf else CausiloRegressor
    # Exercise real CUDA head widths and kernels with the official 1.5 weights.
    path = checkpoint15(task) if device == "cpu" else None
    options = dict(model_version="1.5", checkpoint_path=path, device=device, n_estimators=2, use_kv_cache=cache)
    tolerance = 2e-5 if device == "cpu" else 5e-4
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
            np.testing.assert_allclose(result[k], expected[k], atol=tolerance, rtol=tolerance)
            if clf:
                np.testing.assert_array_equal(result[k].argmax(-1), expected[k].argmax(-1))


@pytest.mark.parametrize("cache", [False, True])
def test_ragged_oom_preserves_members_and_fitted_state(checkpoint15, mixed_data, monkeypatch, cache):
    x, q = mixed_data
    y = np.arange(len(x)) % 3
    train = {str(i): (x.iloc[i:], y[i:]) for i in range(4)}
    queries = {key: q.iloc[int(key) :] for key in train}
    model = CausiloClassifier(
        checkpoint_path=checkpoint15("classification"),
        n_estimators=2,
        device="cpu",
        use_kv_cache=cache,
    ).fit_batched(train)
    expected = {k: model.predict_proba_batched({k: v})[k] for k, v in queries.items()}
    attempts = []
    original = ModelRunner.predict_padded

    def limited(self, table, targets, **kwargs):
        attempts.append(kwargs["lengths"][0].tolist())
        if len(table) > 4:
            if cache:
                # A failed temporary group must never alias the fitted projections.
                kwargs["cache"].prediction.layers[0].key.zero_()
                kwargs["cache"].column_ecdf_context.zero_()
            raise torch.cuda.OutOfMemoryError("injected allocation failure")
        return original(self, table, targets, **kwargs)

    monkeypatch.setattr(ModelRunner, "predict_padded", limited)
    result = model.predict_proba_batched(queries)
    lengths = sorted([len(v[0]) for v in train.values()] * 2)
    assert attempts == [lengths, lengths[:4], lengths[4:]]
    for k, v in queries.items():
        np.testing.assert_allclose(result[k], expected[k], atol=2e-5, rtol=2e-5)
        np.testing.assert_array_equal(model.predict_proba_batched({k: v})[k], expected[k])


def test_padding_masks_logits_and_passes_valid_counts(monkeypatch):
    from causilo.v1_5.execution.chunks import key_padding
    from causilo.v1_5.nn.layers.attention import Attention

    attention = Attention(16, 2, scale_query=True).eval()
    query = torch.randn(2, 3, 4, 16)
    context = torch.randn(2, 3, 7, 16)
    expected = torch.stack([attention(query[i], context[i, :, :n]) for i, n in enumerate([5, 7])])
    lengths = torch.tensor([5, 7])
    padding = key_padding(lengths, (2, 3), None, 7)
    counts = []
    scale = attention.scaling.forward

    def capture(projected, count):
        counts.append(count.flatten().tolist())
        return scale(projected, count)

    monkeypatch.setattr(attention.scaling, "forward", capture)
    context[0, :, 5:] = 1e4
    actual = attention(query, context, padding=padding)
    assert counts == [[5] * 3 + [7] * 3]
    torch.testing.assert_close(actual, expected)


def test_context_prefixes_across_partial_column_tiles():
    from causilo.v1_5.execution.chunks import context_padding
    from causilo.v1_5.nn.layers.attention import Attention

    # Select the CUDA layout logic using host tensors, so CPU CI also exercises
    # the prefix ranges and the unmasked attention path.
    counts = (4, 4, 7, 6)
    spec = (torch.tensor(counts), counts)
    layout = context_padding(spec, (4, 3), slice(2, 11), 7, torch.device("cuda"))
    assert layout.ranges == ((slice(0, 4), 4), (slice(4, 7), 7), (slice(7, 9), 6))
    assert layout.lengths.tolist() == [4] * 4 + [7] * 3 + [6] * 2
    attention = Attention(16, 2, scale_query=True).eval()
    query = torch.randn(9, 4, 16)
    context = torch.randn(9, 7, 16)
    with torch.inference_mode():
        expected = torch.stack(
            [attention(query[i], context[i, :n]) for i, n in enumerate(layout.lengths.tolist())]
        )
        q, kv = attention.project(query, context)
        actual = attention.attend(q, kv, layout)
    torch.testing.assert_close(actual, expected)
