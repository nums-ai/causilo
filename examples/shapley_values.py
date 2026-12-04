"""Attribute regression predictions to features with Shapley values."""

import numpy as np
from _model_options import model_options
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split

from causilo import CausiloRegressor
from causilo.interpretability import shapley_values

options = model_options(__doc__)

X, y = load_diabetes(return_X_y=True, as_frame=True)
X_train, X_test, y_train, _ = train_test_split(X, y, random_state=0)
model = CausiloRegressor(use_kv_cache=True, **options).fit(X_train, y_train)

# Ten features: exact values from all 1,024 coalitions, with removed features set to NaN.
result = shapley_values(model, X_test.iloc[:5])
importance = np.abs(result.values).mean(axis=0)
for name, value in sorted(zip(result.feature_names, importance), key=lambda item: -item[1]):
    print(f"{name:>4}: {value:8.2f}")
print("Base + attributions:", result.base_values + result.values.sum(axis=1))
print("Predictions:        ", model.predict(X_test.iloc[:5]))
