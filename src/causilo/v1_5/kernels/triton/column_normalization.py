"""Read strided column vectors and emit a contiguous FP32 grid for projection."""

import torch
import triton
import triton.language as tl

from .residual_normalization import _inverse_rms


@triton.jit(do_not_specialize=["features", "rows", "count", "sb", "sf", "sr"])
def _normalize_columns(x, weight, y, features, rows, count, sb, sf, sr, eps: tl.constexpr):
    # Logical order is (member, feature, row, channel). The row stride can
    # include latent tokens and the feature stride can include query rows.
    i = tl.program_id(0).to(tl.int64) * 4 + tl.arange(0, 4)
    col = tl.arange(0, 256)
    group = i // rows
    base = (group // features) * sb + (group % features) * sf + (i % rows) * sr
    valid = i[:, None] < count
    value = tl.load(x + base[:, None] + col[None, :], valid, other=0.0)
    scale = _inverse_rms(value, 4, 256, eps)
    normalized = (scale * value) * tl.load(weight + col)[None, :]
    tl.store(y + i[:, None] * 256 + col[None, :], normalized, valid)


def normalize_columns(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    # The tiled runner collapses members and features into one dimension.
    grid = x.unsqueeze(0) if x.ndim == 3 else x
    count = x.numel() // 256
    output = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):
        _normalize_columns[(triton.cdiv(count, 4),)](
            grid, weight, output, grid.shape[1], grid.shape[2], count, *grid.stride()[:3], eps,
            num_warps=4, enable_fp_fusion=False,
        )
    return output
