"""Packed multihead attention and its residual layer."""

from __future__ import annotations

import math
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache import KVPair
from ..frequency import FrequencyWeights
from .feedforward import FeedForward
from .functional import can_normalize_heads, scaled_attention, unit_rms
from .normalization import create_norm
from .scaling import QueryScale


class Attention(nn.Module):
    """Packed attention with unit-RMS heads and optional learned query scaling.

    Inputs use (*batch, rows, width). Projected queries and context K/V use
    (*batch, heads, rows, head_width) with matching leading axes.
    """

    def __init__(self, width: int, heads: int, *, scale_query: bool, reuse_query_content: bool = False) -> None:
        super().__init__()
        self.width = width
        self.heads = heads
        self.projection = nn.Linear(width, 3 * width)
        self.output = nn.Linear(width, width)
        self.scaling = (
            QueryScale(heads, width // heads, reuse_content=reuse_query_content) if scale_query else None
        )

    def _heads(self, rows: Tensor) -> Tensor:
        return rows.view(*rows.shape[:-1], self.heads, self.width // self.heads).transpose(-3, -2)

    def _normalized_heads(self, projection: Tensor) -> Tensor:
        # Fresh Q and K occupy disjoint slices from V, even when packed together.
        return unit_rms(self._heads(projection))

    def prepare_query(self, rows: Tensor) -> Tensor:
        """Project and normalize Q to attend to prepared context."""
        query = F.linear(rows, self.projection.weight[:self.width], self.projection.bias[:self.width])
        return self._normalized_heads(query)

    def _can_interleave(self, rows: Tensor) -> bool:
        # Limit layout changes to the runner's FP16 autocast path. Explicit .half()
        # calls outside autocast retain PyTorch's planar projection layout.
        return (
            can_normalize_heads(rows, self.width // self.heads)
            and not torch.compiler.is_compiling()
            and torch.is_autocast_enabled("cuda") and torch.get_autocast_dtype("cuda") == torch.float16
        )

    def _project_kv(self, rows: Tensor, *, layout: Literal["split", "planar", "interleaved"]) -> KVPair:
        packed = F.linear(
            rows, self.projection.weight[self.width:], self.projection.bias[self.width:],
        )
        if layout == "interleaved" and packed.dtype == torch.float16 and packed.is_contiguous():
            from ...kernels.triton.head_normalization import normalize_interleaved_keys_

            normalize_interleaved_keys_(packed, self.heads)
            key, value = packed.split(self.width, dim=-1)
            return KVPair(self._heads(key), self._heads(value))
        if layout == "split":
            key, value = packed.split(self.width, dim=-1)
        else:
            # Match the K/V packing used by PyTorch's joint projection in prefill.
            key, value = packed.unflatten(-1, (2, self.width)).movedim(-2, 0).contiguous().unbind(0)
        return KVPair(self._normalized_heads(key), self._heads(value))

    def prepare_context(self, rows: Tensor, *, match_prefill: bool = False) -> KVPair:
        """Project K/V alone, optionally matching the layout of a joint prefill."""
        if not match_prefill:
            return self._project_kv(rows, layout="split")
        return self._project_kv(rows, layout="interleaved" if self._can_interleave(rows) else "planar")

    def project(
        self,
        query: Tensor,
        context: Tensor,
        *,
        separate_kv: bool = False,
    ) -> tuple[Tensor, KVPair]:
        """Project Q/K/V together for a direct or prefill attention step."""
        if not separate_kv and query is not context and self._can_interleave(context):
            return self.prepare_query(query), self._project_kv(context, layout="interleaved")
        # Column prefill uses separate K and V projections of the same normalized context.
        # A distinct view selects those projections by identity and shares the context storage.
        values = context.view_as(context) if separate_kv else context
        query, key, value = F._in_projection_packed(
            query, context, values,
            self.projection.weight, self.projection.bias,
        )
        return self._normalized_heads(query), KVPair(self._normalized_heads(key), self._heads(value))

    def attend(
        self, query: Tensor, context: KVPair, weights: FrequencyWeights | None = None,
        *, full_query_count: int | None = None,
    ) -> Tensor:
        """Attend with projected tensors and return (*batch, queries, width)."""
        batch_shape = query.shape[:-3]
        attn_mask = None
        if weights is not None:
            context_rows = context.key.shape[-2]
            bias = weights.key_bias(query)
            if bias.shape != (*batch_shape, context_rows):
                raise ValueError(f"Key bias should have shape {(*batch_shape, context_rows)}, but got {bias.shape}")
            attn_mask = bias.reshape(-1, 1, 1, context_rows)
        batch_size = math.prod(batch_shape)
        queries = query.reshape(batch_size, *query.shape[-3:])
        keys = context.key.reshape(batch_size, *context.key.shape[-3:])
        values = context.value.reshape(batch_size, *context.value.shape[-3:])
        if self.scaling is not None:
            count = keys.shape[-2] if weights is None else weights
            queries = self.scaling(queries, count)
        result = scaled_attention(queries, keys, values, attn_mask, full_query_count=full_query_count)
        result = result.reshape(query.shape)
        merged = result.transpose(-3, -2).contiguous().view(*batch_shape, query.shape[-2], self.width)
        return self.output(merged)

    def forward(self, query: Tensor, context: Tensor, *, full_query_count: int | None = None) -> Tensor:
        projected, keys = self.project(query, context)
        return self.attend(projected, keys, full_query_count=full_query_count)


class AttentionLayer(nn.Module):
    """Pre-normalized attention and feedforward residual updates."""

    def __init__(self, width: int, heads: int, expansion: int, *, scale_query: bool) -> None:
        super().__init__()
        self.attention = Attention(width, heads, scale_query=scale_query)
        self.feedforward = FeedForward(width, expansion)
        self.attention_norm = create_norm(width)
        self.feedforward_norm = create_norm(width)

    def _feedforward_input(self, rows: Tensor, update: Tensor) -> tuple[Tensor, Tensor]:
        combined = rows + update
        return combined, self.feedforward_norm(combined)

    def _finish(self, rows: Tensor, update: Tensor) -> Tensor:
        combined, normalized = self._feedforward_input(rows, update)
        output = self.feedforward(normalized)
        del normalized
        return combined + output

    def prepare(self, context: Tensor, *, match_prefill: bool = False) -> KVPair:
        """Prepare K/V for replay without advancing any query rows."""
        return self.attention.prepare_context(self.attention_norm(context), match_prefill=match_prefill)

    def query(self, rows: Tensor, context: KVPair, weights: FrequencyWeights | None = None) -> Tensor:
        """Apply the residual layer using reusable context K/V."""
        query = self.attention.prepare_query(self.attention_norm(rows))
        update = self.attention.attend(query, context, weights)
        del query
        combined, normalized = self._feedforward_input(rows, update)
        del update
        output = self.feedforward(normalized)
        del normalized
        return combined + output

    def forward(
        self,
        rows: Tensor,
        context: Tensor | None = None,
        *,
        context_rows: int | None = None,
        weights: FrequencyWeights | None = None,
        separate_kv: bool = False,
    ) -> Tensor:
        query, keys = self._project(rows, context, context_rows, separate_kv=separate_kv)
        update = self.attention.attend(query, keys, weights)
        del query, keys
        # Release the attention output in the owning frame before expanding the grid.
        combined, normalized = self._feedforward_input(rows, update)
        del update
        output = self.feedforward(normalized)
        del normalized
        return combined + output

    def prefill(
        self,
        rows: Tensor,
        context: Tensor | None = None,
        *,
        context_rows: int | None = None,
        weights: FrequencyWeights | None = None,
    ) -> tuple[Tensor, KVPair]:
        """Advance rows and return their layer's context K/V."""
        query, keys = self._project(rows, context, context_rows)
        update = self.attention.attend(query, keys, weights)
        del query
        # Keep the projected K/V for replay, but release the update before expansion.
        combined, normalized = self._feedforward_input(rows, update)
        del update
        output = self.feedforward(normalized)
        del normalized
        return combined + output, keys

    def _project(
        self,
        rows: Tensor,
        context: Tensor | None,
        context_rows: int | None,
        *,
        separate_kv: bool = False,
    ) -> tuple[Tensor, KVPair]:
        normalized = self.attention_norm(rows)
        if context_rows is not None:
            context = normalized[..., :context_rows, :]
        else:
            context = self.attention_norm(context)
        return self.attention.project(normalized, context, separate_kv=separate_kv)
