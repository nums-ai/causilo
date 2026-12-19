# Differentiate a prediction with respect to the query

Fit once, choose an objective, and ask PyTorch for the input gradient.

```python
import numpy as np
import torch
from causilo import CausiloRegressor

rng = np.random.default_rng(42)
X = rng.normal(size=(32, 2))
y = 2 * X[:, 0] - X[:, 1]
model = CausiloRegressor(model_version="1.5", n_estimators=1, device="cpu")
model.fit(X, y)

predict = model.differentiable_predictor()
query = torch.tensor([[0.25, -0.5]], requires_grad=True)
prediction = predict(query)
(gradient,) = torch.autograd.grad(prediction.sum(), query)
print(prediction.detach(), gradient)
```

The SDK loads this path on request and returns a CPU tensor with an autograd
graph over the query. Your code chooses the objective and computes derivatives.
Attribution and optimization stay in the calling application.

## Supported inputs and outputs

- Use a numeric, single-table fit with one member (`n_estimators=1` or
  `mode="light"`). Causilo 1.5 supports the CPU Base view. Causilo 1.0
  supports the fitted `none` normalizer. The 1.5 path rejects extreme-range
  fits that need overflow correction.
- Pass a dense, finite 2D float32 or float64 tensor in fitted column order.
  Gradients use original input units. Dropped constant columns have zero
  derivative. Ranks and sorting can change abruptly at ties.
- Regression returns the mean or median in target units. Classification
  returns probabilities or native logits in `classes_` order. Select with
  `output_type="mean"`, `"median"`, `"probability"` or `"logits"`.
  Categorical fits, ECOC and multiple members are unsupported.

## Cache lifetime

The first call copies the fitted KV cache or builds a private one when caching
was disabled. Reuse the callable to avoid repeating this work. The private
cache takes additional memory, and each live graph retains activations.
Use small query batches, release unused graphs and recreate the callable after
refitting. Save the fitted estimator separately.
