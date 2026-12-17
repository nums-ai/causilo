"""Key/value projections for column and prediction layers."""

from __future__ import annotations

from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass(frozen=True)
class KVPair:
    """Projected keys and values shaped (*batch, heads, context_rows, head_width)."""

    key: Tensor
    value: Tensor

    def __getitem__(self, indices) -> KVPair:
        """Slice key/value along batch dimensions."""
        return KVPair(key=self.key[indices], value=self.value[indices])

    def to(self, device) -> KVPair:
        """Move this pair to the requested device."""
        if self.key.device.type != torch.device(device).type:
            return KVPair.from_transfer(tuple(t.to(device) for t in self.transfer_tensors()))
        return KVPair(self.key.to(device), self.value.to(device))

    def transfer_tensors(self) -> tuple[Tensor, ...]:
        """Copy a complete packed projection once, or transfer K and V independently."""
        packed = self._interleaved_projection()
        return (packed,) if packed is not None else (self.key, self.value)

    @classmethod
    def from_transfer(cls, tensors: tuple[Tensor, ...]) -> KVPair:
        """Expose attention heads as views of the destination buffer(s)."""
        if len(tensors) == 2:
            return cls(*tensors)
        key, value = tensors[0].unbind(-3)
        return cls(key.transpose(-3, -2), value.transpose(-3, -2))

    def _interleaved_projection(self) -> Tensor | None:
        """Recover a complete (..., rows, 2, heads, width) projection without copying."""
        key = self.key
        if key.ndim < 3 or not key.numel() or key.dtype != self.value.dtype or key.shape != self.value.shape:
            return None
        heads, rows, width = key.shape[-3:]
        if key.stride(-2) != 2 * heads * width or key.untyped_storage().nbytes() != 2 * key.nbytes:
            return None
        # Inference tensors do not retain a base tensor. Verify both views before
        # using their storage as one projection, excluding slices and unrelated pairs.
        packed = key.as_strided((2 * key.numel(),), (1,), 0).view(*key.shape[:-3], rows, 2, heads, width)
        # Restoring batch axes can change the strides of singleton dimensions.
        k, v = (part.transpose(-3, -2).squeeze() for part in packed.unbind(-3))
        if key.squeeze().is_set_to(k) and self.value.squeeze().is_set_to(v):
            return packed
        return None


@dataclass
class BlockCache:
    """Map each layer index to its prepared K/V."""

    layers: dict[int, KVPair] = field(default_factory=dict)

    def __getitem__(self, indices) -> BlockCache:
        """Slice all layers along the leading batch axes."""
        return BlockCache({index: pair[indices] for index, pair in self.layers.items()})

    def to(self, device) -> BlockCache:
        """Move all layers to the requested device."""
        return BlockCache({index: pair.to(device) for index, pair in self.layers.items()})
