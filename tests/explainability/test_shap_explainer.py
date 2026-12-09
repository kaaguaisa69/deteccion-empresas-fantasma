from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from efd.data import ExperimentData
from efd.explainability import create_explainer
from efd.explainability.shap_run import summarize_attributions
from efd.models import create_detector


@pytest.fixture(scope="module")
def trained() -> tuple[ExperimentData, object]:
    rng = np.random.default_rng(0)
    n = 300
    y = rng.integers(0, 2, n)
    X = pd.DataFrame(
        {
            "informative": y + rng.normal(0, 0.3, n),
            "noise_a": rng.normal(size=n),
            "noise_b": rng.normal(size=n),
        },
        index=[f"E{i:03d}" for i in range(n)],
    )
    data = ExperimentData(features=X, labels=pd.Series(y, index=X.index, name="is_shell"))
    detector = create_detector("xgboost", seed=0, n_estimators=30, max_depth=3, n_jobs=1)
    detector.fit(data, np.arange(0, 200), np.arange(200, 250))
    return data, detector


def test_informative_feature_has_largest_mean_abs_shap(trained) -> None:
    data, detector = trained
    explanation = create_explainer("shap", seed=0).explain(detector, data, np.arange(250, 300))
    ranking = explanation.feature_attributions.abs().mean().sort_values(ascending=False)
    assert ranking.index[0] == "informative"
    assert explanation.edge_attributions is None


def test_index_matches_requested_companies(trained) -> None:
    data, detector = trained
    idx = np.array([270, 255, 290])
    explanation = create_explainer("shap", seed=0).explain(detector, data, idx)
    assert list(explanation.feature_attributions.index) == list(data.node_ids[idx])
    assert list(explanation.feature_attributions.columns) == list(data.features.columns)


def test_summarize_attributions_groups() -> None:
    attributions = pd.DataFrame({"a": [1.0, -1.0], "b": [0.5, 0.5], "c": [-2.0, 2.0]})
    summary = summarize_attributions(attributions, {"tx": ["a", "b"], "st": ["c"]})
    assert [r["feature"] for r in summary["ranking"]] == ["c", "a", "b"]
    assert summary["group_sums"] == {"tx": 1.5, "st": 2.0}
