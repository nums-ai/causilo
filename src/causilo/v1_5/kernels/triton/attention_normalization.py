"""Normalize attention inputs directly into their contiguous FP32 projection layout."""

import torch
import triton
import triton.language as tl

from .residual_normalization import _inverse_rms


@triton.jit(do_not_specialize=["groups", "tokens", "count", "sb", "sg", "st"])
def _normalize(x, weight, y, groups, tokens, count, sb, sg, st, eps: tl.constexpr, prefix: tl.constexpr):
    # Columns group rows by feature. Row attention groups features by row.
    i = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 256)
    group = i // tokens
    base = (group // groups) * sb + (group % groups) * sg + (i % tokens) * st
    valid = i[:, None] < count
    value = tl.load(x + base[:, None] + col[None, :], valid, other=0.0)
    scale = _inverse_rms(value, 4, 256, eps)
    normalized = (scale * value) * tl.load(weight + col)[None, :]
    # Skip the already-normalized latent tokens at the start of each row.
    dest = i + (group + 1) * prefix
    tl.store(y + dest[:, None] * 256 + col[None, :], normalized, valid)


def normalize_grid(
    x: torch.Tensor, weight: torch.Tensor, eps: float, *, query: torch.Tensor | None = None,
) -> torch.Tensor:
    """Read a strided grid, optionally prepending the row query to each group."""
    # Tiled execution can collapse the member and group axes.
    grid = x.unsqueeze(0) if x.ndim == 3 else x
    count = x.numel() // 256
    prefix = 0 if query is None else query.shape[-2]
    output = x.new_empty((*x.shape[:-2], prefix + x.shape[-2], 256))
    if query is not None:
        output[..., :prefix, :].copy_(query)
    with torch.cuda.device(x.device):
        _normalize[(triton.cdiv(count, 4),)](
            grid, weight, output, grid.shape[1], grid.shape[2], count, *grid.stride()[:3], eps, prefix,
            num_warps=4, enable_fp_fusion=False,
        )
    return output
