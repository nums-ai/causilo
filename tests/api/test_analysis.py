import pickle
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from causilo import CausiloClassifier, CausiloRegressor


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_optional_analysis(task, checkpoint15, batch_runtime, mixed_data, monkeypatch, tmp_path):
    X, query = mixed_data
    y = np.arange(len(X)) % 3
    cls = CausiloClassifier if task == "classification" else CausiloRegressor
    model = cls(checkpoint_path=checkpoint15(task), device="cpu", mode="light")
    monkeypatch.setitem(sys.modules, "causilo_explainer", None)
    with pytest.raises(NotFittedError):
        model.predict_with_analysis(query)
    model.fit(X, y)
    expected = model.predict(query)
    assert model._analysis_snapshot()[1] is None
    with pytest.raises(ImportError, match="Causilo Explainer"):
        model.predict_with_analysis(query)

    counts = np.ones(len(X), dtype=int)
    counts[:2] = [0, 2]
    model.fit(X, y, counts, retain_for_analysis=True)
    token, context = model._analysis_snapshot()
    y[1] = counts[1] = 100
    original = X.iloc[1, 0]
    X.iloc[1, 0] = 999
    assert context.features.index.tolist() == list(range(1, len(X)))
    assert context.features.loc[1, "a"] == original
    assert context.labels[1] == 1 and context.counts[1] == 2
    monkeypatch.setitem(sys.modules, "causilo_explainer", SimpleNamespace(
        analyze_prediction=lambda estimator, rows, class_label: (estimator, rows, class_label),
    ))
    result = model.predict_with_analysis(query, class_label=None)
    assert result[0] is model and result[1] is query and result[2] is None
    assert model._analysis_snapshot()[0] is token
    model.save_context(tmp_path / "saved")
    restored = cls.load_context(tmp_path / "saved", device="cpu")
    for other in (restored, pickle.loads(pickle.dumps(model))):
        assert other._analysis_snapshot()[1] is None
        np.testing.assert_allclose(other.predict(query), model.predict(query))
    model.fit(X, y % 3)
    assert model._analysis_snapshot()[0] is not token
    assert model._analysis_snapshot()[1] is None
    assert expected.shape == model.predict(query).shape
    model.fit(X, y % 3, retain_for_analysis=True)
    with pytest.raises(ValueError):
        model.fit(X, [])
    assert not hasattr(model, "_analysis_context")
    with pytest.raises(NotFittedError):
        model.predict_with_analysis(query)
    model.fit(X, y % 3, retain_for_analysis=True)
    model.fit_batched({"one": (X, y % 3)})
    with pytest.raises(NotFittedError):
        model.predict_with_analysis(query)
    assert not hasattr(model, "_analysis_context")


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_explainer_integration(task, checkpoint15, batch_runtime, mixed_data):
    pytest.importorskip("causilo_explainer")
    X, query = mixed_data
    y = np.arange(len(X)) % 3
    counts = np.ones(len(X), dtype=int)
    counts[:3] = [0, 2, 3]
    cls = CausiloClassifier if task == "classification" else CausiloRegressor
    params = dict(checkpoint_path=checkpoint15(task), device="cpu", mode="light")
    model = cls(**params).fit(X, y, counts, retain_for_analysis=True)
    result = model.predict_with_analysis(query)
    assert result.usage()["prediction_calls"] == 1
    assert result.usage()["subset_fits"] == 0
    np.testing.assert_array_equal(result.predictions, model.predict(query))
    first = result.row(0)
    other = cls(**params).fit(X.iloc[2:], y[2:], counts[2:])
    if task == "classification":
        np.testing.assert_allclose(result.probabilities, model.predict_proba(query))
        expected = other.predict_proba(query)[0, list(other.classes_).index(first.class_label)]
    else:
        expected = other.predict(query)[0]
    removal = first.context_effects([1]).result.removals
    assert removal.prediction.iloc[0] == pytest.approx(expected)
    assert result.usage()["subset_fits"] == 1
    model.fit(X, y)
    with pytest.raises(RuntimeError, match="fit changed"):
        first.what_if({"a": 100})
