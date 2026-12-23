"""Optional, in-memory bridge to Causilo Explainer."""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import NotFittedError


@dataclass(frozen=True)
class _AnalysisContext:
    features: pd.DataFrame
    labels: pd.Series
    counts: pd.Series | None
    parameters: dict


def capture_context(model, X, y, sample_count):
    """Keep active rows indexed by original position, even for duplicate input indexes."""
    if not isinstance(X, pd.DataFrame) or not X.columns.is_unique:
        raise ValueError("retain_for_analysis=True requires a DataFrame with unique columns")
    features = X.reset_index(drop=True).copy()
    labels = pd.Series(np.asarray(y).reshape(-1), copy=True)
    counts = None
    if sample_count is not None:
        counts = pd.Series(np.asarray(sample_count), copy=True)
        counts = counts[counts > 0]
        features, labels = features.loc[counts.index], labels.loc[counts.index]
    return _AnalysisContext(features, labels, counts, deepcopy(model.get_params(deep=False)))


class AnalysisMixin:
    def _analysis_snapshot(self):
        """Shared protocol with the optional package. Never serialize this token or table."""
        if not hasattr(self, "n_features_in_"):
            raise NotFittedError("Call single-table fit successfully before analysis")
        token = self.__dict__.setdefault("_analysis_token", object())
        return token, getattr(self, "_analysis_context", None)

    def predict_with_analysis(self, X, *, class_label=None):
        """Predict a DataFrame once and return an interactive PredictionAnalysis.

        Classifiers return labels and probabilities. Select class_label for
        comparisons across rows. Regressors return means. Further calls such
        as .row(0).what_if(...) may run additional inference. Install Causilo
        Explainer separately and fit with retain_for_analysis=True for context
        effects. A subsequent fit invalidates new scoring on this session.
        """
        self._analysis_snapshot()
        try:
            from causilo_explainer import analyze_prediction
        except ImportError as error:
            if error.name != "causilo_explainer":
                raise
            raise ImportError(
                "Install or update Causilo Explainer with "
                "pip install --upgrade git+https://github.com/nums-ai/causilo-explainer.git"
            ) from error
        return analyze_prediction(self, X, class_label=class_label)
