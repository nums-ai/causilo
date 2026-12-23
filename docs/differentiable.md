# Input gradients (experimental)

Use `differentiable_predictor()` to measure how a prediction responds locally
to a numeric query. The fitted context and model weights stay fixed. The
callable returns predictions with a PyTorch graph so you can choose an
objective and differentiate it in your application.

Call the method on the estimator you already fitted. It uses every fitted
member, including the default ensembles (four classifiers or eight regressors
in 1.5, eight members in 1.0). It never refits, samples new rows or switches
to Light mode. If the fit is unsupported, the method raises
`NotImplementedError`.

## Regression

```python
import numpy as np
import torch
from causilo import CausiloRegressor

rng = np.random.default_rng(42)
X = rng.normal(size=(32, 2))
y = 2 * X[:, 0] - X[:, 1]
model = CausiloRegressor(device="cpu")
model.fit(X, y)

predict = model.differentiable_predictor()
query = torch.tensor([[0.25, -0.5]], requires_grad=True)
prediction = predict(query)
np.testing.assert_allclose(
    prediction.detach().numpy(), model.predict(query.detach().numpy()),
    atol=3e-5, rtol=3e-5,
)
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

classifier = CausiloClassifier(device="cpu").fit(X, y > 0)
predict_proba = classifier.differentiable_predictor()
positive = classifier.classes_.tolist().index(True)
probability = predict_proba(query)[:, positive]
(gradient,) = torch.autograd.grad(probability.sum(), query)
print(probability.detach(), gradient)
```

The default `output_type="probability"` gives probability change per input
unit. Use `output_type="logits"` to differentiate native logits instead.

## What the ensemble differentiates

The graph follows the fitted transforms, column permutations and feature
signs. For classification, it restores class order and averages logits
before applying softmax. For default 1.5 regression, it restores target
signs and drops the two highest and two lowest values at each quantile.
The mean integrates the resulting quantiles. Changes in which members
survive trimming can change the local derivative.

## Interpreting a local gradient

Causilo 1.5 embeds each value and its empirical rank among the context rows.
Autograd holds that discrete rank fixed. The separate rank-Gaussian
preprocessing view uses interpolation, whose local slope is included.
Crossing a context value can cause a jump in the prediction. At a jump
or sorting tie a unique derivative may not exist,
even when PyTorch returns a finite gradient.

A finite difference across a jump includes that change. Integrating local
gradients along a path can miss it, so attributions may fail to sum to the
prediction difference. Check proposed edits or optimization steps with
`predict` or `predict_proba` on the same fitted estimator.

## Inputs and cache lifetime

- Use one fitted numeric table. Causilo 1.5 requires a CPU fit with a
  shared context. Independently sampled member contexts (when `max_context`
  triggers per-member sampling) and extreme-range fits requiring overflow
  correction are unsupported. Neither version supports categorical fits or
  ECOC here.
- Pass a nonempty, dense, finite 2D float32 or float64 tensor in fitted
  column order. Set `requires_grad=True` outside inference mode. Predictions
  are CPU tensors. Dropped constant columns have zero input derivative.
- Reuse the callable. The first call copies the fitted KV cache or builds
  a private cache **even with `use_kv_cache=False`**. Cache memory grows
  with the number of members and context rows. Small query batches
  reduce activation memory but do not shrink the context cache.
- Release graphs after use. Save the fitted estimator separately and
  recreate the callable after refitting or restoring the estimator.

## Experimental integration API

The SDK loads the implementation on demand. The callable and these helpers
may change between releases. Applications can use them without accessing
the estimator's private engine.

- `n_estimators_` reports the actual number of fitted members.
- `n_features_in_`, `feature_names_in_` (possibly `None`) and `device` describe
  the fit. Pass `feature_names=` when calling the predictor to verify names
  and order against a named fit.
- `predict(query, return_preprocessed=True)` returns `(prediction, prepared)`.
  Its columns map to original indices via `retained_features_`. Check
  `preprocessed_space_` before interpreting derivatives of `prepared`.
  For ensembles, `"retained_input"` means retained columns in original units
  on CPU before the member transforms. For one member, `"normalized"` means
  the normalized query on the model device. Differentiate with respect to
  `query` for original units and full column order in either case.
- `prepare()` warms the private cache and returns a diagnostic string.
  `check_fitted()` raises if the fitted context or weights have changed.
  Both checks and cache preparation run automatically during prediction.
