"""Query gradients through a shared-context Causilo 1.5 ensemble."""

from math import log

import numpy as np
import torch
from torch import Tensor, nn

from .._query_transforms import compress, gaussian_view
from .execution.cache import ContextCache
from .execution.fit import FitState
from .execution.outputs import _MEAN_MASS, _MEAN_WEIGHTS, trimmed_member_quantiles
from .execution.quantiles import regression_stats
from .execution.runner import ModelRunner
from .execution.serialization import _copy_cache_to_cpu


def _block_views(values, block):
    """Match FeatureViews.transform using the statistics of this fitted block."""
    center, scale = torch.as_tensor(block.center), torch.as_tensor(block.scale)
    scaled = (values - center) / scale
    lower, upper = map(torch.as_tensor, block.bounds[0])
    base = compress(scaled, lower, upper)
    if torch.isinf(scaled).any():
        # Compute the logarithmic tail without overflowing the difference.
        rows, cols = torch.where(torch.isinf(scaled))
        half = values[rows, cols] * 0.5 - center[cols] * 0.5
        tail = half.abs().log() - scale[cols].log() + log(4)
        base[rows, cols] = torch.where(half < 0, lower[cols] - tail, upper[cols] + tail)
    yield base.float()
    if block.robust_center is not None:
        z = (scaled - torch.as_tensor(block.robust_center)) / torch.as_tensor(block.robust_scale)
        finite = z.masked_fill(torch.isinf(z), 0)
        robust = finite / torch.hypot(torch.ones_like(finite), finite / 3)
        robust = torch.where(torch.isinf(z), 3 * z.sign(), robust)
        yield compress(robust, *block.bounds[1]).float()
    if block.rank_normalizer is not None:
        yield gaussian_view(values, block.rank_normalizer).float()


class QueryModule(nn.Module):
    def __init__(self, engine, state, output_type: str) -> None:
        super().__init__()
        data = state.dataset
        if not isinstance(state, FitState):
            raise NotImplementedError("Differentiable prediction requires one context shared by all members")
        if data.codec is not None:
            raise NotImplementedError("ECOC differentiable prediction is not supported")
        if data.encoder.categorical_columns:
            raise NotImplementedError("Categorical features do not have continuous input derivatives")
        if engine.device.type != "cpu":
            raise NotImplementedError("Causilo 1.5 differentiable prediction requires a CPU fit")

        self.blocks = data.normalizer.blocks
        if any(block.extreme_offsets for block in self.blocks):
            raise NotImplementedError("Extreme-range normalization is not supported for differentiation")
        self.model = engine.model
        self.output_type = output_type
        self.target = data.target_preprocessor.encoder_
        self.limits = data.target_limits
        self.plan = data.ensemble
        self.count = len(self.plan.feature_signs)
        self.retained = tuple(np.asarray(data.encoder.numerical_columns)[data.columns.order].tolist())
        self.ties = data.columns.ties

    def _views(self, query):
        parts = query.split([block.width for block in self.blocks], dim=1)
        blocks = [_block_views(part, block) for part, block in zip(parts, self.blocks, strict=True)]
        return tuple(torch.cat(view, dim=1) for view in zip(*blocks, strict=True))

    def single_view(self, query: Tensor) -> Tensor:
        return self._views(query)[0]

    def prepare(self, engine, state: FitState) -> tuple[ContextCache, ...]:
        self.runner = ModelRunner(self.model, engine.device, track_grad=True)
        self.weights = _copy_cache_to_cpu(state.runner.weights)
        caches = state.caches if state.caches is not None else state.runner.build_cache(state.dataset)
        return _copy_cache_to_cpu(caches)

    def forward(self, query: Tensor, caches: tuple[ContextCache, ...]) -> Tensor:
        # Duplicate context columns have identical transforms. Resolve their
        # ties per row, keeping the gradient connected to the original columns.
        if self.ties:
            ordered = query.clone()
            for start, stop in self.ties:
                ordered[:, start:stop] = query[:, start:stop].sort(dim=1, stable=True).values
            query = ordered
        views = (query,) if self.count == 1 else self._views(query)
        signs = torch.as_tensor(self.plan.feature_signs)
        outputs = []
        start = 0
        for cache in caches:
            stop = start + cache.context_shape[0]
            table = torch.stack([views[i] for i in self.plan.feature_views[start:stop]])
            table = table * signs[start:stop, None]
            outputs.append(self.runner.predict_cached(table, cache, weights=self.weights))
            start = stop
        if start != self.count:
            raise ValueError("Cache count does not match the fitted ensemble")
        raw = torch.cat(outputs)
        if self.plan.class_permutations is not None:
            order = torch.as_tensor(self.plan.class_permutations)[:, None, :]
            return raw.gather(2, order.expand_as(raw)).float().mean(dim=0)
        return self._regression(raw)

    def _regression(self, raw):
        signs = torch.as_tensor(self.plan.target_signs)[:, None]
        trim = self.plan.trim_count
        scale, offset = float(self.target.scale_[0]), float(self.target.mean_[0])
        if not trim:
            points = regression_stats(raw, self.output_type, None)
            return (points * signs).double().mean(dim=0) * scale + offset

        # Both supported statistics use symmetric probability grids. A
        # negative target reverses the grid before trimming at each level.
        _, levels, _ = trimmed_member_quantiles(self.output_type, None)
        values = regression_stats(raw, "quantiles", levels)
        aligned = torch.where(signs[..., None] < 0, -values.flip(-1), values)
        kept = aligned.sort(dim=0).values[trim:-trim]
        quantiles = kept.double().mean(dim=0) * scale + offset
        if self.output_type == "median":
            return quantiles[:, 0]
        lower = quantiles[:, 0].clamp_max(float(self.limits[0]))
        upper = quantiles[:, -1].clamp_min(float(self.limits[1]))
        return (
            quantiles @ torch.as_tensor(_MEAN_WEIGHTS)
            + lower * (_MEAN_MASS[0] * 0.5) + upper * (_MEAN_MASS[-1] * 0.5)
        )
