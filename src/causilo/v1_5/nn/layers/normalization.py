"""RMS normalization with a fixed epsilon across inference dtypes."""

import torch
from torch import Tensor, nn

from ...kernels import HAS_TRITON
from ..model_config import ROW_LATENTS
from .hooks import has_forward_hooks

# Smaller residuals finish in PyTorch before a specialized CUDA launch saves wall time.
_MIN_FUSED_ELEMENTS = 8 * 1024 * 1024
# The isolated kernel wins earlier, but predictions can still be launch-bound at 32 MiB.
_MIN_STRIDED_ELEMENTS = 16 * 1024 * 1024  # 64 MiB of FP32 values


def _can_normalize_grid(x: Tensor, norm: nn.RMSNorm) -> bool:
    """Match the vectorized FP32 CUDA reduction used by the width-256 checkpoint."""
    return (
        x.numel() >= _MIN_STRIDED_ELEMENTS
        and x.is_cuda and HAS_TRITON and torch.version.hip is None
        and not torch.compiler.is_compiling() and not norm.training and torch.is_inference_mode_enabled()
        and x.layout == torch.strided and x.ndim in (3, 4) and x.shape[-1] == 256
        and x.dtype == torch.float32 and not x.is_neg()
        and x.stride(-1) == 1 and all(s > 0 for s in x.stride()[:-1])
        and norm.normalized_shape == (256,) and norm.eps is not None
        and norm.weight is not None and norm.weight.shape == (256,)
        and norm.weight.dtype == x.dtype and norm.weight.device == x.device
        and norm.weight.is_contiguous() and not norm.weight.is_neg()
        # Match the alignment of the four-value loads in the native CUDA path.
        and norm.weight.storage_offset() % 4 == 0 and x.storage_offset() % 4 == 0
    )


class ColumnRMSNorm(nn.RMSNorm):
    """Read large transposed grids and sliced column tiles without a contiguous copy."""

    def forward(self, x: Tensor) -> Tensor:
        if not x.is_contiguous() and _can_normalize_grid(x, self):
            from ...kernels.triton.attention_normalization import normalize_grid

            return normalize_grid(x, self.weight, self.eps)
        return super().forward(x)


def row_context(query: Tensor, features: Tensor, norm: nn.Module) -> Tensor:
    """Pack the normalized query and features without a full-size feature temporary."""
    if (
        type(norm) is nn.RMSNorm and _can_normalize_grid(features, norm)
        and query.shape == (*features.shape[:-2], ROW_LATENTS, 256)
        and query.dtype == features.dtype and query.device == features.device
        # Packing bypasses the second call to norm. Preserve observable calls.
        and "forward" not in vars(norm)
        and getattr(norm, "_compiled_call_impl", True) is None
        and not has_forward_hooks(norm)
    ):
        from ...kernels.triton.attention_normalization import normalize_grid

        return normalize_grid(features, norm.weight, norm.eps, query=query)
    return torch.cat((query, norm(features)), dim=-2)


def create_norm(width: int, norm_type: type[nn.RMSNorm] = nn.RMSNorm) -> nn.RMSNorm:
    return norm_type(width, eps=1e-5)


def large_residual(rows: Tensor, *, extra_elements: int = 0) -> bool:
    return rows.numel() + extra_elements >= _MIN_FUSED_ELEMENTS and rows.shape[-1] == 256


def _row_period(rows: Tensor) -> int | None:
    if rows.is_contiguous():
        return 0
    if rows.stride()[-2:] == (rows.shape[-1], 1) and all(
        size == 1 or stride == 0 for size, stride in zip(rows.shape[:-2], rows.stride()[:-2])
    ):
        return rows.shape[-2]
    return None


def feedforward_residual(
    rows: Tensor, update: Tensor, norm: nn.RMSNorm, *, prefix: int = 0,
) -> tuple[Tensor, Tensor]:
    """Return the full residual and the normalized rows used by the feedforward projections."""
    if (
        HAS_TRITON
        and rows.is_cuda
        and torch.version.hip is None
        and not torch.is_grad_enabled()
        and torch.is_autocast_enabled("cuda")
        and torch.get_autocast_dtype("cuda") == torch.float16
        and update.dtype == torch.float16
        and rows.dtype in (torch.float16, torch.float32)
        and rows.shape == update.shape
        and rows.device == update.device
        and update.is_contiguous()
        and rows.shape[-1] == 256
        and norm.eps is not None
        and norm.normalized_shape == (rows.shape[-1],)
        and norm.weight is not None
        and norm.weight.dtype == torch.float32
        and norm.weight.is_contiguous()
        and norm.weight.device == rows.device
        and not torch.compiler.is_compiling()
    ):
        # Column latents can share one row template across all batch dimensions.
        period = _row_period(rows)
        if period is not None:
            from ...kernels.triton.residual_normalization import prepare_feedforward

            return prepare_feedforward(rows, update, norm.weight, norm.eps, period, prefix)
    residual = rows + update
    return residual, norm(residual[..., :prefix, :] if prefix else residual)
