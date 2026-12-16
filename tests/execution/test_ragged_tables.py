"""Cross-table padding must be invisible to all valid queries."""

import numpy as np
import pytest
import torch

from causilo import CausiloClassifier, CausiloRegressor
from causilo.v1_5.execution.chunks import ChunkPlan
from causilo.v1_5.execution.memory import Stage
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
    singles = {key: cls(**options).fit(*pair) for key, pair in train.items()}
    model = cls(**options).fit_batched(train)

    def independent():
        return {
            k: fitted.predict_proba(queries[k]) if clf else fitted.predict(queries[k], **kw)
            for k, fitted in singles.items()
        }

    expected = independent()
    if tiled:
        choose = ChunkPlan.choose
        tile_embedding = True

        def limited(items, workload, device):
            plan = choose(items, workload, device)
            if tile_embedding or workload.stage != Stage.FEATURE_EMBEDDING:
                plan.limit = min(plan.limit, 3 if items < 100 else 37)
            return plan

        monkeypatch.setattr(ChunkPlan, "choose", staticmethod(limited))
        # Standalone CUDA projections can round differently with different
        # embedding tiles. Also compare with only the transformer tiled below.
        tiled_expected = independent()
        tile_embedding = False
    calls = []
    original = ModelRunner._encode_rows

    def observe(self, features, *args, **kwargs):
        calls.append(features.shape)
        return original(self, features, *args, **kwargs)

    monkeypatch.setattr(ModelRunner, "_encode_rows", observe)
    predict = model.predict_proba_batched if clf else model.predict_batched
    request = {k: dict(X=v, **kw) for k, v in queries.items()}
    def check(order, reference):
        calls.clear()
        result = predict(order)
        assert list(result) == list(order)
        assert len(calls) == 1 and calls[0][0] == 4
        assert calls[0][2] == len(q) + (0 if cache else len(x))
        for k in queries:
            np.testing.assert_allclose(result[k], reference[k], atol=tolerance, rtol=tolerance)
            if clf:
                np.testing.assert_array_equal(result[k].argmax(-1), reference[k].argmax(-1))

    for order in (request, dict(reversed(request.items()))):
        check(order, expected)
        if tiled:
            tile_embedding = True
            check(order, tiled_expected)
            tile_embedding = False


@pytest.mark.parametrize("cache", [False, True])
def test_project_tables_preserves_feature_shapes_and_query_offset(cache):
    from causilo.v1_5.execution.column import FeatureEmbeddingRunner

    shapes = [(4, 3, 2), (5, 2, 1)]
    offset = 0 if cache else 5
    features = torch.randn(4, 3, offset + 2, 1)
    context = torch.randn(4, 3, 5, 1) if cache else None
    targets = None if cache else torch.randn(4, 5)
    calls = []

    def project(cells, reference, labels):
        calls.append((cells.shape, reference.shape if cache else labels.shape))
        return cells

    project.width = 1
    runner = FeatureEmbeddingRunner(project, torch.device("cpu"))
    actual = runner.project_tables(features, targets, context, shapes)
    expected = torch.zeros_like(actual)
    for index, (length, width, queries) in enumerate(shapes):
        section = slice(2 * index, 2 * index + 2)
        rows = queries if cache else length + queries
        assert calls[index] == ((2, width, rows, 1), (2, width, length, 1) if cache else (2, width, length))
        if not cache:
            expected[section, :length, :width] = features[section, :width, :length].transpose(1, 2)
        expected[section, offset:offset + queries, :width] = features[
            section, :width, offset:offset + queries
        ].transpose(1, 2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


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


@pytest.mark.pretrained
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_cached_cuda_wide_features_use_valid_row_prefixes(monkeypatch):
    import pandas as pd

    train, queries = {}, {}
    for i in range(2):
        rng = np.random.default_rng(4242 + i)
        n, width = 1000 + 13 * i, 128 + i
        x = rng.standard_normal((n + 64, width), dtype=np.float32)
        y = np.digitize(x[:n, 0] + 0.3 * x[:n, 1], [0] if i else [-0.5, 0.5])
        x[rng.random(x.shape) < 0.01] = np.nan
        x = pd.DataFrame(x, columns=[f"x{j}" for j in range(width)])
        x["cat"] = rng.choice(["red", "blue", "green", None], size=len(x))
        train[str(i)] = (x.iloc[:n], y)
        queries[str(i)] = x.iloc[n:]
    model = CausiloClassifier(
        model_version="1.5", device="cuda", use_kv_cache=True, n_estimators=1,
    ).fit_batched(train)
    expected = model.predict_proba_batched(queries, batch_tables=False)
    original = ModelRunner._encode_rows
    widths = []

    def observe(self, features, *args, **kwargs):
        widths.append(kwargs["widths"][1])
        return original(self, features, *args, **kwargs)

    monkeypatch.setattr(ModelRunner, "_encode_rows", observe)
    for request in (queries, dict(reversed(queries.items()))):
        result = model.predict_proba_batched(request)
        assert list(result) == list(request)
        for key, value in result.items():
            np.testing.assert_allclose(value, expected[key], atol=5e-4, rtol=5e-4)
            np.testing.assert_array_equal(value.argmax(-1), expected[key].argmax(-1))
    assert widths == [(129, 130), (129, 130)]


@pytest.mark.pretrained
@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize("width", [65, 129])
def test_cached_cuda_embedding_avoids_single_column_remainder(monkeypatch, width):
    train, queries = {}, {}
    for i in range(2):
        rng = np.random.default_rng(83 + i)
        x = rng.standard_normal((1064, width), dtype=np.float32)
        y = x[:1000, 0] + 0.3 * x[:1000, 1]
        x[rng.random(x.shape) < 0.01] = np.nan
        train[str(i)] = (x[:1000], y)
        queries[str(i)] = dict(X=x[1000:], output_type="quantiles", quantiles=[0.1, 0.4, 0.9])
    model = CausiloRegressor(
        model_version="1.5", device="cuda", use_kv_cache=True, n_estimators=2,
    ).fit_batched(train)
    expected = model.predict_batched(queries, batch_tables=False)
    choose = ChunkPlan.choose
    projections, forwards = [], []

    def limited(items, workload, device):
        plan = choose(items, workload, device)
        if workload.stage == Stage.FEATURE_EMBEDDING:
            # A single shared projection would leave a one-column final tile.
            plan.limit = min(plan.limit, 4 * width - 1)
            projections.append(items)
        elif workload.stage == Stage.PREDICTION:
            forwards.append(items)
        return plan

    monkeypatch.setattr(ChunkPlan, "choose", staticmethod(limited))
    result = model.predict_batched(queries)
    assert projections == [2 * width, 2 * width]
    assert forwards == [4]
    for key, value in result.items():
        np.testing.assert_allclose(value, expected[key], atol=5e-4, rtol=5e-4)
