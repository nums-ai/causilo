"""Single-member query path for Causilo 1.0."""

import numpy as np
from torch import Tensor, nn

from .execution.runner import ModelCache, ModelRunner
from .outputs import reduce_regression_output
from .serialization import transfer_state


class QueryModule(nn.Module):
    def __init__(self, engine, state, output_type: str) -> None:
        super().__init__()
        data = state.dataset
        if len(data.members) != 1:
            raise NotImplementedError("Differentiable prediction requires n_estimators=1")
        if state.codec is not None:
            raise NotImplementedError("ECOC differentiable prediction is not supported")
        if data.encoder.categories:
            raise NotImplementedError("Categorical features do not have continuous input derivatives")
        self.member = data.members[0]
        norm = data.normalizers[self.member.normalization]
        if self.member.normalization != "none" or norm.normalizer is not None or norm.quantile_scale is not None:
            raise NotImplementedError("Differentiable prediction supports the fitted none normalizer only")
        if output_type == "logits" and len(data.target_encoder.classes_) > min(10, engine.model.config.outputs):
            raise NotImplementedError("Differentiable logits require the public predict_logits class limit")

        self.model = engine.model
        self.output_type = output_type
        self.target = data.target_encoder
        self.retained = tuple(np.asarray(data.encoder.continuous)[data.encoder.retained].tolist())
        self.statistics = norm.center, norm.spread, norm.lower, norm.upper

    def prepare(self, engine, state) -> ModelCache:
        data = state.dataset
        self.weights = engine._frequency_weights(data)
        if state.caches is not None:
            _, cache = state.cached_members()[0]
            return transfer_state(cache, engine.device, clone=True)
        features = data.training_table("none")[:, self.member.feature_order]
        return ModelRunner(self.model).build_cache(
            engine._tensor(features), engine._tensor(data.targets_for(self.member)), weights=self.weights,
        )

    def forward(self, query: Tensor, cache: ModelCache) -> Tensor:
        table = query[:, self.member.feature_order][None]
        raw = ModelRunner(self.model).predict_cached(table, cache, weights=self.weights)[0]
        if self.output_type in ("probability", "logits"):
            return raw[:, self.member.class_order].float().cpu()
        point = reduce_regression_output(raw, self.output_type)
        if self.output_type == "median":
            point = point[:, raw.shape[-1] // 2]
        return point.cpu().double() * float(self.target.scale_[0]) + float(self.target.mean_[0])
