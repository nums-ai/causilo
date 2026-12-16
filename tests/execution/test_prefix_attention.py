"""Layout and length invariants for ragged 1.5 attention."""

import pytest
import torch

from causilo.v1_5.execution.chunks import context_padding
from causilo.v1_5.nn.cache import KVPair
from causilo.v1_5.nn.layers import attention


@pytest.mark.parametrize("cache_layout", [False, True])
@pytest.mark.parametrize("tile", [None, slice(1, 5), slice(2, 4)])
def test_attention_uses_valid_views_and_preserves_order(monkeypatch, cache_layout, tile):
    # Use CPU tensors to exercise the GPU prefix dispatch, including a partial tile.
    lengths = (5, 8, 4)
    layout = context_padding((torch.tensor(lengths), lengths), (3, 2), tile, 8, torch.device("cuda"))
    leading = (3, 2) if tile is None else (tile.stop - tile.start,)
    module = attention.Attention(16, 2, scale_query=False).eval()
    with torch.inference_mode():
        query = torch.randn(*leading, 7, 2, 8).transpose(-3, -2)
        key, value = torch.randn(2, *leading, 8, 2, 8).transpose(-3, -2).unbind(0)
        if cache_layout:
            key, value = key.contiguous(), value.contiguous()
        flattened = [x.reshape(-1, *x.shape[-3:]) for x in (query, key, value)]
        q, k, v = flattened
        expected = []
        for i, length in enumerate(layout.lengths.tolist()):
            # A padded key or value reaching the attention kernel would poison the result.
            k[i, :, length:] = torch.nan
            v[i, :, length:] = torch.nan
            result = torch.nn.functional.scaled_dot_product_attention(
                q[i], k[i, :, :length], v[i, :, :length]
            )
            expected.append(result.transpose(0, 1).reshape(7, 16))
        expected = module.output(torch.stack(expected).reshape(*leading, 7, 16))
        calls = []
        original = attention.scaled_attention

        def observe(queries, keys, values, **kwargs):
            for part, source in zip((queries, keys, values), flattened, strict=True):
                assert part.untyped_storage().data_ptr() == source.untyped_storage().data_ptr()
            calls.append((queries.shape[0], keys.shape[-2]))
            return original(queries, keys, values, **kwargs)

        monkeypatch.setattr(attention, "scaled_attention", observe)
        actual = module.attend(query, KVPair(key, value), layout)
        assert calls == [(s.stop - s.start, n) for s, n in layout.ranges]
        torch.testing.assert_close(actual, expected)
