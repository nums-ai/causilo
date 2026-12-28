"""Intermediate buffers can go away once their last consumer has finished."""

import weakref

import pytest
import torch

from causilo.v1_5.nn import column, row
from causilo.v1_5.nn.layers.attention import Attention
from causilo.v1_5.nn.model_config import ROW_LATENTS


@pytest.mark.parametrize("path", ["forward", "query", "prefill"])
@pytest.mark.parametrize("large", [False, True])
@torch.inference_mode()
def test_column_drops_attention_output_before_expansion(monkeypatch, path, large):
    layer = column.ColumnAttention(32, 4, 2, scale_query=False).eval()
    rows = torch.randn(2, 12, 7, 32).transpose(1, 2)
    context = torch.randn(2, 7, 4, 32)
    monkeypatch.setattr(column, "large_residual", lambda _: large)
    keys = layer.prepare(context)
    query = layer.attention.prepare_query(layer.attention_norm(rows))
    residual = rows + layer.attention.attend(query, keys)
    expected = residual + layer.feedforward(layer.feedforward_norm(residual))
    outputs = []

    def remember(module, inputs, output):
        outputs.append(weakref.ref(output))

    def check(module, inputs):
        assert outputs[-1]() is None

    with (
        layer.attention.output.register_forward_hook(remember),
        layer.feedforward.value.register_forward_pre_hook(check),
    ):
        if path == "prefill":
            actual, cache = layer.prefill(rows, context)
            torch.testing.assert_close(cache.key, keys.key, rtol=0, atol=0)
            torch.testing.assert_close(cache.value, keys.value, rtol=0, atol=0)
        elif path == "query":
            actual = layer.query(rows, keys)
        else:
            actual = layer(rows, context)
    assert len(outputs) == 1
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("large", [False, True])
@torch.inference_mode()
def test_row_releases_broadcast_inputs_before_scaling(monkeypatch, large):
    layer = row.RowLayer(32, 4, final=False).eval()
    latents = torch.randn(2, ROW_LATENTS, 32)
    features = torch.randn(2, 24, 32)[:, ::2]
    monkeypatch.setattr(row, "large_residual", lambda *args, **kwargs: large)
    # A hook forces the normal module call and provides an independent reference.
    seen = []
    with layer.broadcast.register_forward_pre_hook(lambda module, args: seen.append(args[0].shape)):
        expected = layer(latents, features, packed=True)
    assert seen == [(2, ROW_LATENTS + 12, 32)]
    inputs = []
    project = layer.broadcast.project

    def remember(query, context):
        inputs.extend((weakref.ref(query), weakref.ref(context)))
        return project(query, context)

    def check(module, args):
        assert len(inputs) == 2
        assert all(ref() is None for ref in inputs)
        assert args[1] == ROW_LATENTS

    monkeypatch.setattr(layer.broadcast, "project", remember)
    with layer.broadcast.scaling.register_forward_pre_hook(check):
        actual = layer(latents, features, packed=True)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_row_keeps_global_broadcast_hooks():
    layer = row.RowLayer(32, 4, final=False).eval()
    latents = torch.randn(2, ROW_LATENTS, 32)
    features = torch.randn(2, 12, 32)
    calls = []

    def observe(module, args, output):
        if module is layer.broadcast:
            calls.append(args[0].shape[-2])

    with torch.nn.modules.module.register_module_forward_hook(observe):
        layer(latents, features)
    assert calls == [ROW_LATENTS + 12]


@pytest.mark.parametrize("route", ["override", "subclass", "compiled"])
@torch.inference_mode()
def test_row_keeps_custom_broadcast(monkeypatch, route):
    layer = row.RowLayer(32, 4, final=False).eval()
    calls = []
    original = layer.broadcast.forward

    def forward(query, context, *, full_query_count=None):
        calls.append(full_query_count)
        return original(query, context, full_query_count=full_query_count)

    if route == "subclass":
        class CustomAttention(Attention):
            def forward(self, *args, **kwargs):
                return forward(*args, **kwargs)

        layer.broadcast = CustomAttention(32, 4, scale_query=True).eval()
    elif route == "compiled":
        monkeypatch.setattr(layer.broadcast, "_compiled_call_impl", forward)
    else:
        monkeypatch.setattr(layer.broadcast, "forward", forward)
    layer(torch.randn(2, ROW_LATENTS, 32), torch.randn(2, 12, 32))
    assert calls == [None]


def test_row_training_gradients():
    layer = row.RowLayer(32, 4, final=False).train()
    features = torch.randn(2, 12, 32, requires_grad=True)
    layer(torch.randn(2, ROW_LATENTS, 32), features, packed=True).sum().backward()
    assert torch.isfinite(features.grad).all()
