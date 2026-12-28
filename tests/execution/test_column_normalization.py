from unittest.mock import patch

import pytest
import torch
from torch import nn

from causilo.v1_5.kernels import HAS_TRITON
from causilo.v1_5.nn.column import ColumnAttention
from causilo.v1_5.nn.layers import normalization
from causilo.v1_5.nn.layers.attention import AttentionLayer

cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON and torch.version.hip is None),
    reason="Requires CUDA and Triton",
)


def test_column_norm_keeps_checkpoints_hooks_and_gradients():
    original = AttentionLayer(256, 4, 2, scale_query=True)
    layer = ColumnAttention(256, 4, 2, scale_query=True)
    layer.load_state_dict(original.state_dict(), strict=True)
    assert type(original.attention_norm) is type(layer.feedforward_norm) is nn.RMSNorm
    seen = []
    layer.attention_norm.register_forward_hook(lambda module, args, out: seen.append(args[0]))
    x = torch.randn(2, 3, 5, 256).transpose(1, 2).requires_grad_()
    actual = layer.attention_norm(x)
    expected = original.attention_norm(x)
    assert len(seen) == 1 and seen[0] is x
    assert torch.equal(actual, expected)
    grads = torch.autograd.grad(actual.sum(), (x, layer.attention_norm.weight))
    reference = torch.autograd.grad(expected.sum(), (x, original.attention_norm.weight))
    torch.testing.assert_close(grads, reference, rtol=0, atol=0)


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("layout", ["suffix", "transpose", "tile"])
def test_strided_column_norm_matches_cuda_exactly(layout, monkeypatch):
    from causilo.v1_5.kernels.triton import column_normalization as kernel

    monkeypatch.setattr(normalization, "_MIN_STRIDED_ELEMENTS", 1)
    norm = ColumnAttention(256, 4, 2, scale_query=True).attention_norm.cuda().eval()
    norm.weight.normal_(1, 0.2)
    # Include a tail shorter than the four vectors processed by each program.
    if layout == "tile":
        x = torch.randn(5, 15, 256, device="cuda")[:, :11]
    elif layout == "transpose":
        x = torch.randn(3, 15, 9, 256, device="cuda")[:, :11, 4:].transpose(1, 2)
    else:
        x = torch.randn(3, 5, 15, 256, device="cuda")[:, :, :11]
    before = x.clone()
    with torch.autocast("cuda", dtype=torch.float16), patch.object(
        kernel, "normalize_columns", wraps=kernel.normalize_columns,
    ) as run:
        actual = norm(x)
        expected = nn.functional.rms_norm(x, (256,), norm.weight, norm.eps)
    run.assert_called_once()
    assert torch.equal(x, before)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


@cuda
def test_column_norm_falls_back_for_small_or_unsupported_inputs(monkeypatch):
    from causilo.v1_5.kernels.triton import column_normalization as kernel

    norm = ColumnAttention(256, 4, 2, scale_query=False).attention_norm.cuda().eval()
    x = torch.randn(2, 9, 256, device="cuda")[:, :7]
    with patch.object(kernel, "normalize_columns", side_effect=AssertionError("unexpected kernel")):
        with torch.inference_mode():
            norm(x)
            monkeypatch.setattr(normalization, "_MIN_STRIDED_ELEMENTS", 1)
            norm(x.contiguous())
            norm(x[:1].expand_as(x))
            half = normalization.ColumnRMSNorm(256, eps=1e-5, device="cuda", dtype=torch.float16)
            half.eval()(x.half())
            norm(torch.randn(2, 256, 7, device="cuda").transpose(1, 2))
            norm.train()(x)
        norm.eval()(x).sum().backward()
        assert norm.weight.grad is not None


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("rows", [255, 256, 257])
def test_column_norm_uses_kernel_from_64_mib(rows):
    from causilo.v1_5.kernels.triton import column_normalization as kernel

    # With 256 features, 256 rows give exactly 64 MiB of FP32 input.
    x = torch.randn(1, rows, 256, 256, device="cuda").transpose(1, 2)
    norm = normalization.ColumnRMSNorm(256, eps=1e-5, device="cuda").eval()
    expected = nn.functional.rms_norm(x, (256,), norm.weight, norm.eps)
    with patch.object(kernel, "normalize_columns", wraps=kernel.normalize_columns) as run:
        actual = norm(x)
    assert run.call_count == int(rows >= 256)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0, check_stride=True)


@cuda
@torch.inference_mode()
def test_column_norm_keeps_native_view_and_weight_checks(monkeypatch):
    from causilo.v1_5.kernels.triton import column_normalization as kernel

    monkeypatch.setattr(normalization, "_MIN_STRIDED_ELEMENTS", 1)
    norm = normalization.ColumnRMSNorm(256, eps=1e-5, device="cuda").eval()
    x = torch.randn(2, 9, 256, device="cuda")[:, :7]

    def check(view):
        expected = nn.functional.rms_norm(view, (256,), norm.weight, norm.eps)
        torch.testing.assert_close(norm(view), expected, rtol=0, atol=0)

    with patch.object(kernel, "normalize_columns", side_effect=AssertionError("unexpected kernel")):
        check(torch._neg_view(x))
        check(torch.randn(2, 7, 257, device="cuda")[..., 1:])
        norm.weight = nn.Parameter(torch._neg_view(norm.weight))
        check(x)
        norm.weight = nn.Parameter(torch.ones(257, device="cuda")[1:])
        check(x)
        norm.weight = nn.Parameter(torch.ones(128, device="cuda"))
        with pytest.raises(RuntimeError, match="weight"):
            norm(x)
