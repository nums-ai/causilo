from unittest.mock import patch

import pytest
import torch
from torch import nn

from causilo.v1_5.kernels import HAS_TRITON
from causilo.v1_5.nn.layers import normalization
from causilo.v1_5.nn.row import RowLayer

cuda = pytest.mark.skipif(
    not (torch.cuda.is_available() and HAS_TRITON and torch.version.hip is None),
    reason="Requires NVIDIA CUDA and Triton",
)


def test_gather_preserves_gradients_and_context_order():
    norm = normalization.create_norm(16)
    latents = torch.randn(3, 4, 16, requires_grad=True)
    features = torch.randn(3, 5, 16, requires_grad=True)

    def attend(query, context):
        return query + context.mean(dim=-2, keepdim=True)

    actual = RowLayer._gather(latents, features, attend, norm)
    query = norm(latents)
    expected = latents + attend(query, torch.cat((query, norm(features)), dim=-2))
    inputs = (latents, features, norm.weight)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    torch.testing.assert_close(
        torch.autograd.grad(actual.sum(), inputs), torch.autograd.grad(expected.sum(), inputs),
        atol=0, rtol=0,
    )


@pytest.mark.parametrize("scope", ["local", "global"])
@torch.inference_mode()
def test_gather_honors_hooks_on_both_normalizations(scope, monkeypatch):
    # Force the size and device check to pass without requiring CUDA.
    monkeypatch.setattr(normalization, "_can_normalize_grid", lambda x, norm: True)
    norm = normalization.create_norm(256).eval()
    latents, features = torch.randn(2, 4, 256), torch.randn(2, 7, 256)
    observed = []

    def hook(module, args, value):
        if module is norm:
            observed.append(args[0])
            return value + len(observed)

    def attend(query, context):
        torch.testing.assert_close(context[:, :4], query)
        torch.testing.assert_close(context[:, 4:], nn.functional.rms_norm(features, (256,), norm.weight, norm.eps) + 2)
        return query

    register = norm.register_forward_hook if scope == "local" else nn.modules.module.register_module_forward_hook
    with register(hook):
        RowLayer._gather(latents, features, attend, norm)
    assert len(observed) == 2 and observed[0] is latents and observed[1] is features


@pytest.mark.parametrize("attribute", ["forward", "_compiled_call_impl"])
@torch.inference_mode()
def test_row_context_respects_custom_norm_call(attribute, monkeypatch):
    # An individually compiled norm can run inside an eager parent.
    monkeypatch.setattr(normalization, "_can_normalize_grid", lambda x, norm: True)
    norm = normalization.create_norm(256).eval()
    latents, features = torch.randn(2, 4, 256), torch.randn(2, 7, 256)
    calls = []

    def custom(x):
        calls.append(x)
        return x + len(calls)

    monkeypatch.setattr(norm, attribute, custom)
    actual = normalization.row_context(norm(latents), features, norm)
    assert len(calls) == 2 and calls[0] is latents and calls[1] is features
    torch.testing.assert_close(actual, torch.cat((latents + 1, features + 2), dim=-2), rtol=0, atol=0)


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("layout", ["dense", "packed", "tile", "transpose"])
def test_row_context_matches_cuda_with_incomplete_last_block(layout, monkeypatch):
    from causilo.v1_5.kernels.triton import attention_normalization as kernel

    monkeypatch.setattr(normalization, "_MIN_STRIDED_ELEMENTS", 1)
    norm = normalization.create_norm(256).cuda().eval()
    norm.weight.normal_(1, 0.2)
    if layout == "tile":
        features = torch.randn(7, 13, 256, device="cuda")[:, 4:]
    elif layout == "packed":
        features = torch.randn(3, 7, 13, 256, device="cuda")[:, :, 4:]
    elif layout == "transpose":
        features = torch.randn(3, 9, 7, 256, device="cuda").transpose(1, 2)
    else:
        features = torch.randn(3, 7, 9, 256, device="cuda")
    query = norm(torch.randn(*features.shape[:-2], 4, 256, device="cuda"))
    before = features.clone()
    expected = torch.cat((query, norm(features)), dim=-2)
    with torch.autocast("cuda", dtype=torch.float16), patch.object(
        kernel, "normalize_grid", wraps=kernel.normalize_grid,
    ) as dispatch:
        actual = normalization.row_context(query, features, norm)
    dispatch.assert_called_once()
    assert torch.equal(features, before)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)


@cuda
@torch.inference_mode()
@pytest.mark.parametrize("tokens", [255, 256, 257])
def test_row_context_uses_kernel_from_64_mib(tokens):
    from causilo.v1_5.kernels.triton import attention_normalization as kernel

    # Logical FP32 size is one 256-vector group below, at or above 64 MiB.
    x = torch.randn(1, tokens, 256, 256, device="cuda").transpose(1, 2)
    row = normalization.create_norm(256).cuda().eval()
    query = torch.randn(1, 256, 4, 256, device="cuda")
    expected = row(x)
    with patch.object(kernel, "normalize_grid", wraps=kernel.normalize_grid) as dispatch:
        packed = normalization.row_context(query, x, row)
    assert dispatch.call_count == int(tokens >= 256)
    torch.testing.assert_close(packed, torch.cat((query, expected), dim=-2), atol=0, rtol=0, check_stride=True)


@cuda
def test_row_context_unsupported_paths_remain_native(monkeypatch):
    from causilo.v1_5.kernels.triton import attention_normalization as kernel

    norm = normalization.create_norm(256).cuda().eval()
    x = torch.randn(2, 9, 256, device="cuda")
    query = x[:, :4]

    def check(features, q=query, layer=norm):
        actual = normalization.row_context(q, features, layer)
        expected = torch.cat((q, layer(features)), dim=-2)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0, check_stride=True)

    with patch.object(kernel, "normalize_grid", side_effect=AssertionError("unexpected kernel")):
        with torch.inference_mode():
            check(x)
            monkeypatch.setattr(normalization, "_MIN_STRIDED_ELEMENTS", 1)
            check(x, query[:, :3])
            check(x, query.half())
            check(x[:1].expand_as(x))
            check(torch.randn(2, 256, 9, device="cuda").transpose(1, 2))
            check(x, layer=nn.RMSNorm(256, elementwise_affine=False, device="cuda").eval())
            check(x, layer=nn.RMSNorm(256, eps=None, device="cuda").eval())
            check(x, layer=norm.train())
            norm.eval()
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                check(x)
            with patch.object(normalization, "HAS_TRITON", False):
                check(x)
        with torch.no_grad():
            check(x)
        normalization.row_context(query, x, norm).sum().backward()
        assert norm.weight.grad is not None
