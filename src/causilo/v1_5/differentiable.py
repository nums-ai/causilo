"""Single-member query path for Causilo 1.5."""

import numpy as np
from torch import Tensor, nn

from .execution.cache import ContextCache
from .execution.fit import FitState
from .execution.quantiles import regression_stats
from .execution.runner import ModelRunner
from .execution.serialization import _copy_cache_to_cpu


class QueryModule(nn.Module):
    def __init__(self, engine, state, output_type: str) -> None:
        super().__init__()
        data = state.dataset
        if not isinstance(state, FitState) or len(data.ensemble.feature_signs) != 1:
            raise NotImplementedError("Differentiable prediction requires one context and n_estimators=1")
        if data.codec is not None:
            raise NotImplementedError("ECOC differentiable prediction is not supported")
        if data.encoder.categorical_columns:
            raise NotImplementedError("Categorical features do not have continuous input derivatives")
        if engine.device.type != "cpu":
            raise NotImplementedError("Causilo 1.5 differentiable prediction requires a CPU fit")

        # The single member uses the Base view and identity feature and target signs.
        blocks = data.normalizer.blocks
        if any(block.extreme_offsets for block in blocks):
            raise NotImplementedError("Extreme-range normalization is not supported for differentiation")
        self.model = engine.model
        self.output_type = output_type
        self.target = data.target_preprocessor.encoder_
        self.num_classes = data.num_classes
        self.retained = tuple(np.asarray(data.encoder.numerical_columns)[data.columns.order].tolist())
        self.ties = data.columns.ties
        stats = [(block.center, block.scale, *block.bounds[0]) for block in blocks]
        self.statistics = tuple(np.concatenate(parts) for parts in zip(*stats, strict=True))

    def prepare(self, engine, state: FitState) -> ContextCache:
        # The inference runner builds inference tensors even when the fit was uncached.
        self.runner = ModelRunner(self.model, engine.device, track_grad=True)
        self.weights = _copy_cache_to_cpu(state.runner.weights)
        caches = state.caches if state.caches is not None else state.runner.build_cache(state.dataset)
        return _copy_cache_to_cpu(caches[0])

    def forward(self, query: Tensor, cache: ContextCache) -> Tensor:
        # Identical fitted columns have identical transforms. Sort only their
        # query values, keeping the original input-to-gradient mapping intact.
        if self.ties:
            ordered = query.clone()
            for start, stop in self.ties:
                ordered[:, start:stop] = query[:, start:stop].sort(dim=1, stable=True).values
            query = ordered
        raw = self.runner.predict_cached(query[None], cache, weights=self.weights)[0]
        if self.num_classes:
            return raw.float()
        point = regression_stats(raw, self.output_type, None)
        return point.double() * float(self.target.scale_[0]) + float(self.target.mean_[0])
