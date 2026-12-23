"""Opt-in, fixed-context prediction with gradients over the query only."""

from copy import deepcopy
from math import log

import torch
from torch import Tensor

from .estimators import fitted_engine
from .model_selection import RUNTIME15_FORMAT


def _tensor_stamp(value: Tensor):
    version = None if torch.is_inference(value) else value._version
    return id(value), version, value.device, value.dtype, tuple(value.shape), value.data_ptr()


def _query_module(engine, state, output_type):
    # Dispatch on the fitted checkpoint, even if set_params changed the next fit.
    if engine.source.architecture == RUNTIME15_FORMAT:
        from .v1_5.differentiable import QueryModule
    else:
        from .v1_0.differentiable import QueryModule
    return QueryModule(engine, state, output_type)


class DifferentiablePredictor:
    """Experimental callable for local derivatives with a fixed context.

    Use the estimator factory. The integration attributes and cache helpers
    described in docs/differentiable.md may change between releases.
    """

    def __init__(self, estimator, *, output_type: str | None = None) -> None:
        engine = fitted_engine(estimator)
        state = engine.require_state()
        self.task = engine.task
        choices = ("probability", "logits") if self.task == "classification" else ("mean", "median")
        self.output_type = choices[0] if output_type is None else output_type
        if not isinstance(self.output_type, str) or self.output_type not in choices:
            raise ValueError(f"output_type must be one of {choices}")

        self._estimator = estimator
        self._engine = engine
        self._state = state
        self._model = engine.model
        self._dataset = state.dataset
        self.device = engine.device
        self.n_features_in_ = self._dataset.encoder.width
        self.feature_names_in_ = self._dataset.encoder.names
        with torch.inference_mode(False), torch.no_grad():
            self._query = _query_module(engine, state, self.output_type)
            self.retained_features_ = self._query.retained
            self._fitted_caches = state.caches
            self._cache = None
            self._normalization = tuple(
                torch.tensor(values, device="cpu", dtype=torch.float64) for values in self._query.statistics
            )
            tensors = self._tensors()
            self._stamps = {name: _tensor_stamp(t) for name, t in tensors.items()}
            # Copy the module tree once so a forward never swaps live parameters.
            # Detached views share storage except for inference tensors, which
            # autograd cannot save for backward.
            detached = {
                id(t): t.detach().clone() if torch.is_inference(t) else t.detach()
                for t in tensors.values()
            }
            self._query.model = deepcopy(self._model, memo=detached)
        self.check_fitted()

    def _tensors(self):
        return dict(self._model.named_parameters()) | dict(self._model.named_buffers())

    def check_fitted(self) -> None:
        """Reject refits or replaced weights instead of silently switching context."""
        engine = getattr(self._estimator, "_engine", None)
        if (
            engine is not self._engine
            or engine.state is not self._state
            or engine.model is not self._model
            or self._state.dataset is not self._dataset
            or self._state.caches is not self._fitted_caches
        ):
            raise RuntimeError("Fitted context or weights changed. Create a new differentiable predictor")
        if any(module.training for module in engine.model.modules()):
            raise ValueError("Differentiable prediction requires the fitted model in evaluation mode")
        if {name: _tensor_stamp(t) for name, t in self._tensors().items()} != self._stamps:
            raise RuntimeError("Model parameters or buffers changed. Create a new differentiable predictor")

    def prepare(self) -> str:
        """Warm the private cache and return a diagnostic describing its source."""
        self.check_fitted()
        if self._cache is not None:
            return "reused_private_cache"
        with torch.inference_mode(False), torch.no_grad():
            self._cache = self._query.prepare(self._engine, self._state)
        self.check_fitted()
        if self._fitted_caches is not None:
            return "cloned_fitted_cache"
        return "built_private_cache_from_fitted_context"

    def _validate(self, X, feature_names):
        if not isinstance(X, Tensor) or X.dtype not in (torch.float32, torch.float64):
            raise TypeError("X must be a float32 or float64 torch.Tensor in fitted column order")
        if X.layout != torch.strided:
            raise TypeError("X must be a dense tensor in fitted column order")
        if torch.is_inference(X):
            raise ValueError("Create query tensors outside torch.inference_mode for input differentiation")
        if X.ndim != 2 or not len(X) or X.shape[1] != self.n_features_in_:
            raise ValueError(f"X must have at least one row and {self.n_features_in_} feature columns")
        if feature_names is not None and tuple(feature_names) != self.feature_names_in_:
            raise ValueError("Query feature names must match fitted names and order")
        if not torch.isfinite(X).all():
            raise ValueError("Differentiable queries must contain only finite numeric values")

    def _preprocess(self, X: Tensor) -> Tensor:
        # Convert on CPU to avoid requesting double precision on MPS in backward.
        numeric = X.cpu().double()[:, self.retained_features_]
        center, spread, lower, upper = self._normalization
        scaled = (numeric - center) / spread
        bounded = scaled.clamp(lower, upper)
        tail = torch.asinh(scaled - bounded)
        if self._engine.source.architecture == RUNTIME15_FORMAT and torch.isinf(scaled).any():
            # Match the Base view when a finite query overflows standardization.
            rows, cols = torch.where(torch.isinf(scaled))
            half = numeric[rows, cols] * 0.5 - center[cols] * 0.5
            tail[rows, cols] = half.sign() * (half.abs().log() - spread[cols].log() + log(4))
        prepared = (bounded + tail).float().to(self.device)
        if not torch.isfinite(prepared).all():
            raise ValueError("Fitted preprocessing produced nonfinite query features")
        return prepared

    def __call__(
        self, X: Tensor, *, feature_names=None, return_preprocessed: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """Return CPU predictions, optionally paired with the normalized query.

        X is a dense float tensor in fitted column order. Set requires_grad=True
        to differentiate in original units. Normalized columns follow retained_features_.
        """
        self._validate(X, feature_names)
        self.prepare()
        with torch.inference_mode(False), torch.enable_grad():
            prepared = self._preprocess(X)
            predictions = self._query(prepared, self._cache)
            if self.output_type == "probability":
                predictions = predictions.softmax(dim=-1)
        self.check_fitted()
        return (predictions, prepared) if return_preprocessed else predictions

    def __reduce_ex__(self, protocol):
        raise TypeError("Differentiable predictors are ephemeral. Recreate one from the fitted estimator")
