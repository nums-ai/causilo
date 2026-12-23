"""Query gradients through the fitted Causilo 1.0 ensemble."""

import numpy as np
import torch
from torch import Tensor, nn

from .._query_transforms import compress, gaussian_view
from .execution.runner import ModelCache, ModelRunner
from .outputs import reduce_regression_output
from .serialization import transfer_state


def _power(values, fitted):
    """Apply the two branches of the fitted Yeo-Johnson transform."""
    positive = values >= 0
    lambdas = torch.as_tensor(fitted.power.lambdas_)
    exponent = torch.where(positive, lambdas, 2 - lambdas)
    log_term = torch.log1p(torch.where(positive, values, -values))
    logarithmic = exponent.abs() < torch.finfo(values.dtype).eps
    safe = exponent.masked_fill(logarithmic, 1)
    magnitude = torch.where(logarithmic, log_term, torch.expm1(safe * log_term) / safe)
    transformed = torch.where(positive, magnitude, -magnitude)
    return (transformed - torch.as_tensor(fitted.scale.mean_)) / torch.as_tensor(fitted.scale.scale_)


def _normalize(query, method, norm):
    values = (query - torch.as_tensor(norm.center)) / torch.as_tensor(norm.spread)
    if method == "rank2gaussian":
        return gaussian_view(values, norm).float()
    if method == "robust":
        scaler = norm.normalizer
        values = (values - torch.as_tensor(scaler.center_)) / torch.as_tensor(scaler.scale_)
    elif method == "power":
        values = _power(values, norm.normalizer)
    elif method != "none":
        raise NotImplementedError(f"Unsupported fitted normalization: {method}")
    return compress(values, norm.lower, norm.upper).float()


class QueryModule(nn.Module):
    def __init__(self, engine, state, output_type: str) -> None:
        super().__init__()
        data = state.dataset
        if state.codec is not None:
            raise NotImplementedError("ECOC differentiable prediction is not supported")
        if data.encoder.categories:
            raise NotImplementedError("Categorical features do not have continuous input derivatives")
        if output_type == "logits" and len(data.target_encoder.classes_) > min(10, engine.model.config.outputs):
            raise NotImplementedError("Differentiable logits require the public predict_logits class limit")

        self.members = data.members_by_normalization()
        self.count = len(self.members)
        self.normalizers = data.normalizers
        self.device = engine.device
        self.model = engine.model
        self.output_type = output_type
        self.target = data.target_encoder
        self.retained = tuple(np.asarray(data.encoder.continuous)[data.encoder.retained].tolist())

    def single_view(self, query: Tensor) -> Tensor:
        return _normalize(query, "none", self.normalizers["none"]).to(self.device)

    def prepare(self, engine, state) -> tuple[ModelCache, ...]:
        self.weights = engine._frequency_weights(state.dataset)
        self.runner = ModelRunner(self.model)
        if state.caches is not None:
            return transfer_state(state.caches, engine.device, clone=True)
        return engine._build_caches(self.runner, state.dataset, weights=self.weights)

    def forward(self, query: Tensor, caches: tuple[ModelCache, ...]) -> Tensor:
        views = {"none": query} if self.count == 1 else {
            name: _normalize(query, name, norm).to(self.device) for name, norm in self.normalizers.items()
        }
        predictions = []
        for member, cache in zip(self.members, caches, strict=True):
            table = views[member.normalization][:, member.feature_order][None]
            raw = self.runner.predict_cached(table, cache, weights=self.weights)[0]
            if self.output_type in ("probability", "logits"):
                predictions.append(raw[:, member.class_order].float().cpu())
            else:
                point = reduce_regression_output(raw, self.output_type)
                if self.output_type == "median":
                    point = point[:, raw.shape[-1] // 2]
                predictions.append(point.cpu().double() * float(self.target.scale_[0]) + float(self.target.mean_[0]))
        return torch.stack(predictions).mean(dim=0)
