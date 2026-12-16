"""Compressed row multiplicities used by context attention and empirical ranks."""

from dataclasses import dataclass

import torch
from torch import Tensor


@dataclass(frozen=True, eq=False)
class FrequencyWeights:
    """Counts owned by one fitted runner; identity distinguishes fitted tables."""

    counts: Tensor
    log_counts: Tensor
    total: Tensor

    @classmethod
    def prepare(cls, counts: Tensor):
        # log(n) is a pre-softmax correction. The length-dependent query scale
        # uses the expanded length as if all repetitions were materialized.
        return cls(counts, counts.to(dtype=torch.float32).log(), counts.sum())

    def key_bias(self, queries: Tensor) -> Tensor:
        """Broadcast log counts over the leading axes of projected queries."""
        return self.log_counts.to(device=queries.device).expand(*queries.shape[:-3], -1)


@dataclass(frozen=True, eq=False)
class KeyPadding:
    """Per-item valid prefixes for attention over dense, padded key sequences."""

    lengths: Tensor
    bias: Tensor

    @classmethod
    def prepare(cls, lengths: Tensor, width: int):
        padded = torch.arange(width, device=lengths.device) >= lengths[..., None]
        bias = torch.zeros_like(padded, dtype=torch.float32).masked_fill_(padded, -torch.inf)
        return cls(lengths, bias)

    def key_bias(self, queries: Tensor) -> Tensor:
        return self.bias


@dataclass(frozen=True, eq=False)
class KeyPrefixes:
    """Contiguous batch ranges sharing a valid context length."""

    lengths: Tensor
    ranges: tuple[tuple[slice, int], ...]


KeyWeights = FrequencyWeights | KeyPadding | KeyPrefixes
