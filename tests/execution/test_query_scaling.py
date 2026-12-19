import numpy as np
import pytest
import torch

from causilo import CausiloClassifier
from causilo.v1_5.nn.frequency import FrequencyWeights
from causilo.v1_5.nn.layers.hooks import has_forward_hooks
from causilo.v1_5.nn.layers.scaling import QueryScale, reuse_length_gains
from causilo.v1_5.nn.row import RowLayer


@pytest.mark.parametrize("reuse", [False, True])
def test_query_scale_can_be_captured_as_one_graph(reuse):
    layer = QueryScale(2, 4, reuse_content=reuse).eval()
    query = torch.randn(2, 2, 3, 4)
    with torch.inference_mode():
        compiled = torch.compile(layer, fullgraph=True, backend="eager")
        torch.testing.assert_close(compiled(query, 9), layer(query, 9), atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_query_length_cache_respects_precision_and_does_not_reuse_batched_lengths():
    layer = QueryScale(2, 4).cuda().eval()
    query = torch.randn(2, 2, 3, 4, device="cuda")
    lengths = torch.tensor([8, 11], device="cuda")
    cache = {}
    with torch.inference_mode():
        for autocast in (False, True):
            with torch.autocast("cuda", dtype=torch.float16, enabled=autocast):
                for count in (8, lengths, 8, 13):
                    expected = layer(query, count)
                    with reuse_length_gains(cache):
                        actual = layer(query, count)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert len(cache) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_weighted_length_gains_use_fitted_identity_without_a_device_scalar_read():
    from torch.utils._python_dispatch import TorchDispatchMode

    class NoScalarRead(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            assert func != torch.ops.aten._local_scalar_dense.default
            return func(*args, **(kwargs or {}))

    layer = QueryScale(2, 4).cuda().eval()
    query = torch.randn(2, 2, 3, 4, device="cuda")
    counts = torch.tensor([3, 5, 1], device="cuda")
    first, second = FrequencyWeights.prepare(counts), FrequencyWeights.prepare(counts + 2)
    calls = []
    cache = {}
    with torch.inference_mode():
        for dtype in (torch.float32, torch.float16):
            with torch.autocast("cuda", enabled=dtype == torch.float16):
                for weights in (first, second):
                    expected = layer._length_gain(query, weights.total)
                    with layer.length.register_forward_pre_hook(lambda *args: calls.append(1)), reuse_length_gains(cache):
                        with NoScalarRead():
                            miss = layer._length_gain(query, weights)
                            hit = layer._length_gain(query, weights)
                    assert hit is miss
                    torch.testing.assert_close(hit, expected, atol=0, rtol=0)
    assert len(calls) == 4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
def test_weighted_fitted_length_gains_follow_the_active_stream(checkpoint15, mixed_data):
    table, query = mixed_data
    model = CausiloClassifier(
        device="cuda:0", checkpoint_path=checkpoint15("classification"), n_estimators=1, use_kv_cache=True,
    ).fit(table, np.arange(len(table)) % 3, sample_count=1 + np.arange(len(table)) % 3)
    runner = model._engine.state.runner
    expected = model.predict_proba(query)
    first, second = torch.cuda.current_stream(), torch.cuda.Stream()
    for stream in (second, second, first):
        stream.wait_stream(runner._stream)
        with torch.cuda.stream(stream):
            np.testing.assert_array_equal(model.predict_proba(query), expected)
            assert runner._stream.cuda_stream == stream.cuda_stream


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="Requires NVIDIA CUDA")
@pytest.mark.parametrize("packed", [False, True])
def test_query_gain_matches_fp16_rounding(packed):
    pytest.importorskip("triton")
    from causilo.v1_5.kernels.triton.query_gain import apply_query_gain
    from causilo.v1_5.nn.layers.scaling import CONTENT_GAIN_LIMIT, bounded_multiplier

    content = torch.arange(65536, device="cuda", dtype=torch.int32).short().view(torch.float16).reshape(2, 4, -1, 16)
    if packed:
        query = torch.randn_like(content.transpose(1, 2).contiguous()).transpose(1, 2)
    else:
        query = torch.randn_like(content)
    length = torch.rand(2 if packed else 1, 4, 1, 16, device="cuda", dtype=torch.float16)
    expected = query * (length * bounded_multiplier(content, CONTENT_GAIN_LIMIT))
    actual = apply_query_gain(query, length, content, CONTENT_GAIN_LIMIT)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, equal_nan=True, check_stride=True)


def test_row_content_preserves_checkpoint_and_gradients():
    content = RowLayer(8, 2, final=False).gather.scaling.content
    reference = QueryScale(2, 4).content
    reference.load_state_dict(content.state_dict())
    query = torch.randn(2, 2, 3, 4, requires_grad=True)
    actual = content(query)
    expected = reference(query)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), query), torch.autograd.grad(expected.sum(), query), atol=0, rtol=0,
    )


@pytest.mark.parametrize(("which", "name"), [
    ("project", "_forward_hooks"),
    ("project", "_forward_pre_hooks"),
    ("gelu", "_forward_hooks"),
    ("gelu", "_forward_pre_hooks"),
    ("module", "_global_forward_hooks"),
    ("module", "_global_forward_pre_hooks"),
])
def test_row_content_requires_known_hook_registries(monkeypatch, which, name):
    project, gelu, _ = QueryScale(2, 4, reuse_content=True).content
    owner = {"project": project, "gelu": gelu, "module": torch.nn.modules.module}[which]
    # Only probe the guard while the registry used by Module.__call__ is absent.
    with monkeypatch.context() as patch:
        patch.delattr(owner, name, raising=False)
        assert has_forward_hooks(project, gelu)


def test_row_content_missing_aten_overload_uses_plain_sequence(monkeypatch):
    content = QueryScale(2, 4, reuse_content=True).content.eval().half()
    query = torch.randn(2, 2, 3, 4, dtype=torch.float16)
    with torch.inference_mode():
        expected = torch.nn.Sequential.forward(content, query)
        # Exercise the eager NVIDIA path without requiring a GPU.
        monkeypatch.setattr(torch.Tensor, "is_cuda", True)
        monkeypatch.setattr(torch.version, "hip", None)
        monkeypatch.setattr(torch.ops.aten, "gelu_", object(), raising=False)
        assert content._inplace_gelu(query) is None
        actual = content(query)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip, reason="Requires NVIDIA CUDA")
def test_row_content_reuses_only_unobserved_hidden_projection():
    from torch.utils._python_dispatch import TorchDispatchMode

    content = RowLayer(8, 2, final=False).broadcast.scaling.content.cuda().eval()
    try:
        inplace = torch.ops.aten.gelu_.default
    except AttributeError:
        pytest.skip("In-place GELU unavailable")

    class TrackGelu(TorchDispatchMode):
        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func == inplace:
                reused.append(args[0].shape)
            return func(*args, **(kwargs or {}))

    query = torch.randn(2, 2, 11, 4, device="cuda")
    original = query.clone()
    reused, observed = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16), TrackGelu():
        hidden = content[0](query)
        expected = content[2](content[1](hidden))
        actual = content(query)
        with content[0].register_forward_hook(lambda m, args, result: observed.append(result)):
            hooked = content(query)
    assert reused == [(2, 2, 11, 64)]
    for result in (actual, hooked):
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
    torch.testing.assert_close(observed[0], hidden, atol=0, rtol=0)
    torch.testing.assert_close(query, original, atol=0, rtol=0)
