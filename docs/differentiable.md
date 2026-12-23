# Input gradients (experimental)

Use `differentiable_predictor()` to measure how a prediction responds locally
to a numeric query. The fitted context and model weights stay fixed. The
callable returns predictions with a PyTorch graph so you can choose an
objective and differentiate it in your application.

**Default ensembles are unsupported.** Start with a single member
(`mode="light"` or `n_estimators=1`). Refitting an ensemble in Light mode
changes the predictor, so its gradients cannot explain the original ensemble.

## Regression

```python
import numpy as np
import torch
from causilo import CausiloRegressor

rng = np.random.default_rng(42)
X = rng.normal(size=(32, 2))
y = 2 * X[:, 0] - X[:, 1]
model = CausiloRegressor(model_version="1.5", mode="light", device="cpu")
model.fit(X, y)

predict = model.differentiable_predictor()
query = torch.tensor([[0.25, -0.5]], requires_grad=True)
prediction = predict(query)
(gradient,) = torch.autograd.grad(prediction.sum(), query)
print(prediction.detach(), gradient)
```

The result has one derivative per input cell, in target units per input unit.
The default output is the mean. Pass `output_type="median"` for the median.

## Classification

Using the same `X`, `y` and `query`, choose a class in `classes_` order.
Summing all class probabilities would give a constant objective.

```python
from causilo import CausiloClassifier

classifier = CausiloClassifier(mode="light", device="cpu").fit(X, y > 0)
predict_proba = classifier.differentiable_predictor()
positive = classifier.classes_.tolist().index(True)
probability = predict_proba(query)[:, positive]
(gradient,) = torch.autograd.grad(probability.sum(), query)
print(probability.detach(), gradient)
```

The default `output_type="probability"` gives probability change per input
unit. Use `output_type="logits"` to differentiate native logits instead.

## Interpreting a local gradient

Causilo 1.5 embeds each value and its empirical rank among the context rows.
Autograd holds the rank fixed. Crossing a context value can cause a jump in
the prediction. At a jump or sorting tie a unique derivative may not exist,
even when PyTorch returns a finite gradient.

A finite difference across a jump includes that change. Integrating local
gradients along a path can miss it, so attributions may fail to sum to the
prediction difference. Check proposed edits or optimization steps with
`predict` or `predict_proba` on the same fitted estimator.

## Inputs and cache lifetime

- Fit one numeric table. Causilo 1.5 supports the CPU Base view, excluding
  extreme-range fits that require overflow correction. Causilo 1.0 requires
  the fitted `none` normalizer. Categorical fits and ECOC are unsupported.
- Pass a nonempty, dense, finite 2D float32 or float64 tensor in fitted
  column order. Set `requires_grad=True` outside inference mode. Predictions
  are CPU tensors. Dropped constant columns have zero input derivative.
- Reuse the callable. The first call copies the fitted KV cache or builds
  a private cache **even with `use_kv_cache=False`**. Small query batches
  reduce activation memory but do not shrink the context cache.
- Release graphs after use. Save the fitted estimator separately and
  recreate the callable after refitting or restoring the estimator.

## Experimental integration API

The SDK loads the implementation on demand. The callable and these helpers
may change between releases. Applications can use them without accessing
the estimator's private engine.

- `n_features_in_`, `feature_names_in_` (possibly `None`) and `device` describe
  the fit. Pass `feature_names=` when calling the predictor to verify names
  and order against a named fit.
- `predict(query, return_preprocessed=True)` returns `(prediction, prepared)`.
  The second tensor is the normalized query on the model device. Its columns
  map to original input indices via `retained_features_`. Derivatives with
  respect to this tensor use normalized units.
- `prepare()` warms the private cache and returns a diagnostic string.
  `check_fitted()` raises if the fitted context or weights have changed.
  Both checks and cache preparation run automatically during prediction.
