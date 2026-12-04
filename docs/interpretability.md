# Shapley value explanations

`causilo.interpretability.shapley_values` attributes each prediction to the input
features. It needs no extra dependencies.

```python
from causilo import CausiloClassifier
from causilo.interpretability import shapley_values

clf = CausiloClassifier(use_kv_cache=True).fit(X_train, y_train)
result = shapley_values(clf, X_test.iloc[:20])

result.values       # (rows, features, classes) for classifiers, (rows, features) for regressors
result.base_values  # prediction with every feature removed
result.base_values + result.values.sum(axis=1)  # equals clf.predict_proba(X_test.iloc[:20])
```

Classifiers explain `predict_proba`; regressors explain the `predict` mean.

## Removing a feature

A Shapley value compares predictions with and without a feature, so the explainer
needs a way to remove features. Choose one with `removal`:

| `removal` | Feature outside the coalition | Cost per coalition | Requires |
| --- | --- | --- | --- |
| `"missing"` (default) | set to NaN in the explained rows; the fitted context is unchanged | one prediction | a model fitted with `fit` |
| `"recontextualize"` | dropped from both the context and the explained rows | one context fit and prediction, batched with `fit_batched` | `X_context`, `y_context` |

`"missing"` uses Causilo's native missing-value handling and is the faster option.
Fit with `use_kv_cache=True` so every coalition reuses the cached context.

`"recontextualize"` follows Rundel et al. (2024), *Interpretable Machine Learning
for TabPFN*. Each coalition gets a context containing only its own columns, so the
model never sees a removed feature. With no features at all, it predicts the
context's target mean (regression) or class frequencies (classification). It
clones the estimator's parameters and leaves the estimator you pass unchanged.

## Exact values and sampling

With up to `max_exact_features` features (default 10), every one of the
2<sup>features</sup> coalitions is evaluated and the values are exact. Above that,
`n_permutations` antithetic permutations (default 64) estimate them. Both
satisfy `base_values + values.sum(axis=1) == prediction`. `result.exact` records
which method was used.

`batch_size` sets how many coalitions share one prediction call. Lower it if a
GPU runs out of memory.

## Plotting with SHAP

With [`shap`](https://github.com/shap/shap) installed, `to_shap` returns a
`shap.Explanation`. Classifiers need a class position in `classes_` order:

```python
import shap

shap.plots.beeswarm(result.to_shap(class_index=1))
```
