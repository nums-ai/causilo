"""Torch equivalents of fitted CPU transforms used by query autograd."""

import torch
from torch import Tensor


def compress(values: Tensor, lower, upper) -> Tensor:
    bounded = values.clamp(torch.as_tensor(lower), torch.as_tensor(upper))
    return bounded + torch.asinh(values - bounded)


def gaussian_view(values: Tensor, norm) -> Tensor:
    """Interpolate fitted mid-ranks, with constant tails outside the knots."""
    columns = []
    for column, (knots, probabilities) in zip(values.T, norm.normalizer.knots, strict=True):
        x, p = torch.as_tensor(knots), torch.as_tensor(probabilities)
        if len(x) == 1:
            probability = column * 0 + p[0]
        else:
            point = column.clamp(x[0], x[-1]).contiguous()
            right = torch.searchsorted(x, point).clamp(1, len(x) - 1)
            left = right - 1
            fraction = (point - x[left]) / (x[right] - x[left])
            probability = torch.lerp(p[left], p[right], fraction)
        columns.append(torch.special.ndtri(probability))
    scale = norm.quantile_scale
    result = (torch.stack(columns, dim=1) - torch.as_tensor(scale.mean_)) / torch.as_tensor(scale.scale_)
    return compress(result, norm.lower, norm.upper)
