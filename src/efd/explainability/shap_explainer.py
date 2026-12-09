"""Explicaciones SHAP para los detectores tabulares (G1 y G2)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import shap

from efd.data import ExperimentData
from efd.explainability.base import BaseExplainer, Explanation
from efd.explainability.registry import register_explainer
from efd.models.base import BaseDetector


@register_explainer
class ShapExplainer(BaseExplainer):
    """Valores SHAP de cada variable tabular para la probabilidad de la clase positiva.

    Permite comparar el peso de las variables transaccionales frente al de las estructurales en G2.
    """

    name = "shap"

    def __init__(self, seed: int, **params: Any) -> None:
        """
        Args:
            seed: semilla del experimento, para el muestreo del conjunto de referencia.
            **params: opciones del explicador de ``shap`` tomadas de la configuración.
        """
        self.seed = seed
        self.params = params

    def _explain(self, detector: BaseDetector, data: ExperimentData, idx: np.ndarray) -> Explanation:
        """Calcula los valores SHAP de las filas ``idx`` de la vista tabular.

        Raises:
            TypeError: si el detector no expone un ``model`` de árboles entrenado.
        """
        model = getattr(detector, "model", None)
        if model is None:
            raise TypeError("ShapExplainer requiere un detector de árboles entrenado (atributo 'model').")
        X, _ = data.tabular(idx)
        explainer = shap.TreeExplainer(model, **self.params)
        values = np.asarray(explainer.shap_values(X))
        if values.ndim == 3:  # una salida por clase (bosques aleatorios): se toma la positiva
            values = values[:, :, 1] if values.shape[0] == len(X) else values[1]
        attributions = pd.DataFrame(values, index=data.node_ids[idx], columns=X.columns)
        return Explanation(feature_attributions=attributions, edge_attributions=None)
