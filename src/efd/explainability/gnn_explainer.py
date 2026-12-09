"""Explicaciones con GNNExplainer para los detectores de grafo (G3)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn

from efd.data import TAXPAYER_NODE_TYPE, ExperimentData
from efd.explainability.base import BaseExplainer, Explanation
from efd.explainability.registry import register_explainer
from efd.graph.builder import REPRESENTATIVE_NODE_TYPE
from efd.models.base import BaseDetector
from efd.models.neural import EDGE_TYPES, HeteroGNN, HeteroGNNDetector

EdgeType = tuple[str, str, str]


class _TaxpayerLogitModel(nn.Module):
    """Envoltorio de ``HeteroGNN`` para ``Explainer``: logits de los ``taxpayer``, forma ``(n,)``, en eval."""

    def __init__(self, network: HeteroGNN) -> None:
        super().__init__()
        self.network = network

    def forward(
        self,
        x_dict: dict[str, torch.Tensor],
        edge_index_dict: dict[EdgeType, torch.Tensor],
        edge_attr_dict: dict[EdgeType, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        self.network.eval()
        return self.network(x_dict, edge_index_dict, edge_attr_dict)


@dataclass(frozen=True)
class NodeExplanation:
    """Resultado crudo de explicar un nodo, para calcular fidelidad y exactitud sin recalcular.

    Attributes:
        node_position: posición del nodo ``taxpayer`` explicado (índice en ``data.node_ids``).
        edge_mask: ``dict`` tipo de arista -> tensor ``float32`` en CPU de forma ``(E_tipo,)``, alineado
            con ``detector._inputs(data)[1][tipo]`` (los cuatro ``EDGE_TYPES``). Vale 0 fuera del grafo
            de cómputo del nodo y está en ``[0, 1]`` dentro de él.
        computation_edges: ``dict`` tipo de arista -> tensor ``bool`` ``(E_tipo,)``; ``True`` para las
            aristas dentro de ``num_layers`` saltos hacia el nodo (el subgrafo evaluado).
        feature_mask: tensor ``float32`` ``(F,)`` con la máscara de variables del propio nodo.
        predicted_probability: probabilidad que el modelo asigna al nodo.
    """

    node_position: int
    edge_mask: dict[EdgeType, torch.Tensor]
    computation_edges: dict[EdgeType, torch.Tensor]
    feature_mask: torch.Tensor
    predicted_probability: float


def computation_edges(
    edge_index_dict: Mapping[EdgeType, torch.Tensor], node_position: int, num_layers: int
) -> dict[EdgeType, torch.Tensor]:
    """Aristas que influyen en el logit de un ``taxpayer`` con ``num_layers`` capas de mensajes.

    Con L capas, el logit depende de las aristas cuyo destino está a menos de L saltos (hacia atrás) del
    nodo, incluido el propio nodo (el término raíz lo mantiene en cada capa). Una arista y su inversa se
    tratan por separado. Devuelve máscaras booleanas en CPU.
    """
    reached: dict[str, set[int]] = {TAXPAYER_NODE_TYPE: {int(node_position)}}

    def hits(edge_index: torch.Tensor, dst_type: str) -> torch.Tensor:
        targets = torch.tensor(sorted(reached.get(dst_type, ())), dtype=torch.long, device=edge_index.device)
        return torch.isin(edge_index[1], targets)

    for _ in range(num_layers - 1):
        grown = {node_type: set(ids) for node_type, ids in reached.items()}
        for (src_type, _, dst_type), edge_index in edge_index_dict.items():
            grown.setdefault(src_type, set()).update(edge_index[0][hits(edge_index, dst_type)].tolist())
        reached = grown
    return {edge: hits(edge_index, edge[2]).cpu() for edge, edge_index in edge_index_dict.items()}


@register_explainer
class GNNExplainerAdapter(BaseExplainer):
    """Adapta ``torch_geometric.explain.GNNExplainer`` a la interfaz ``BaseExplainer``.

    Usa ``Explainer`` con ``node_mask_type="attributes"``, ``edge_mask_type="object"``,
    ``explanation_type="model"`` y ``model_config(binary_classification, node, raw)`` sobre un envoltorio
    de ``HeteroGNN`` (en eval) que devuelve el logit de los ``taxpayer``. Explica un nodo a la vez y fija
    ``torch.manual_seed(seed)`` antes de cada explicación.

    ``explain`` devuelve una ``Explanation`` con:

    * ``feature_attributions``: una fila por nodo explicado (índice = ``data.node_ids``) con la máscara de
      variables del propio nodo (columnas = ``data.features.columns`` si coinciden en número con las del
      grafo; si no, ``x0``, ``x1``...).
    * ``edge_attributions``: aristas del grafo de cómputo de cada nodo (``num_layers`` saltos hacia él) con
      columnas ``node`` (empresa explicada), ``source``, ``target``, ``importance`` y ``edge_type``
      (``invoices``, ``invoiced_by``, ``represents`` o ``represented_by``), ordenadas por importancia
      descendente dentro de cada nodo y recortadas a ``top_k`` por nodo si se indicó. Los identificadores de
      empresa son ``data.node_ids``; los de representante son ``"representative:<posición>"``, con la
      posición del nodo ``representative`` en el grafo (el grafo no guarda otro identificador).

    Contrato de ``explain_node(detector, data, node_position, seed=None)``: devuelve un ``NodeExplanation``
    con ``edge_mask`` (``dict`` tipo de arista -> tensor ``(E_tipo,)`` alineado con
    ``detector._inputs(data)[1][tipo]``, 0 fuera del grafo de cómputo), ``computation_edges`` (``dict``
    tipo -> tensor bool ``(E_tipo,)``), ``feature_mask`` ``(F,)`` y ``predicted_probability``. ``seed``
    sustituye a la semilla del adaptador.
    """

    name = "gnn_explainer"

    def __init__(self, seed: int, **params: Any) -> None:
        """
        Args:
            seed: semilla de la explicación (``torch.manual_seed``), para la inicialización de las máscaras.
            **params: ``epochs`` (100), ``lr`` (0,01) y ``top_k`` (aristas por nodo en
                ``edge_attributions``; ``None`` = todas) tomados de la configuración.
        """
        self.seed = seed
        self.params = params
        self.epochs = int(params.get("epochs", 100))
        self.lr = float(params.get("lr", 0.01))
        self.top_k = params.get("top_k")

    def explain_node(
        self,
        detector: BaseDetector,
        data: ExperimentData,
        node_position: int,
        seed: int | None = None,
    ) -> NodeExplanation:
        """Optimiza las máscaras para un nodo ``taxpayer``; el contrato está en el docstring de la clase."""
        from torch_geometric.explain import Explainer, GNNExplainer

        if not isinstance(detector, HeteroGNNDetector) or detector.network is None:
            raise TypeError("GNNExplainerAdapter requiere un detector de grafo heterogéneo entrenado.")
        (position,) = (int(p) for p in data.check_idx([node_position]))
        x_dict, edge_index_dict, edge_attr_dict = detector._to_device(detector._inputs(data))
        torch.manual_seed(self.seed if seed is None else seed)
        explainer = Explainer(
            model=_TaxpayerLogitModel(detector.network),
            algorithm=GNNExplainer(epochs=self.epochs, lr=self.lr),
            explanation_type="model",
            node_mask_type="attributes",
            edge_mask_type="object",
            model_config={"mode": "binary_classification", "task_level": "node", "return_type": "raw"},
        )
        kwargs = {} if edge_attr_dict is None else {"edge_attr_dict": edge_attr_dict}
        explanation = explainer(x_dict, edge_index_dict, index=position, **kwargs)
        inside = computation_edges(edge_index_dict, position, len(detector.network.layers))
        edge_mask = {}
        for edge in EDGE_TYPES:
            mask = explanation.edge_mask_dict[edge].detach().float().cpu()
            edge_mask[edge] = torch.where(inside[edge], mask, torch.zeros_like(mask))
        feature_mask = explanation.node_mask_dict[TAXPAYER_NODE_TYPE][position].detach().float().cpu()
        detector.network.eval()
        with torch.no_grad():
            logits = detector.network(x_dict, edge_index_dict, edge_attr_dict)
        probability = float(torch.sigmoid(logits[position]))
        return NodeExplanation(position, edge_mask, inside, feature_mask, probability)

    def _explain(self, detector: BaseDetector, data: ExperimentData, idx: np.ndarray) -> Explanation:
        """Optimiza las máscaras de variables y aristas para cada nodo de ``idx``."""
        node_ids = data.node_ids
        results = [self.explain_node(detector, data, int(i)) for i in idx]
        edge_index_dict = detector._inputs(data)[1]  # type: ignore[attr-defined]
        width = results[0].feature_mask.numel() if results else data.features.shape[1]
        columns = (
            list(data.features.columns)
            if width == data.features.shape[1]
            else [f"x{i}" for i in range(width)]
        )
        features = pd.DataFrame(
            np.vstack([r.feature_mask.numpy() for r in results]) if results else np.empty((0, width)),
            index=node_ids[idx],
            columns=columns,
        )

        def label(node_type: str, positions: np.ndarray) -> np.ndarray:
            if node_type == TAXPAYER_NODE_TYPE:
                return node_ids.to_numpy()[positions]
            return np.array([f"{REPRESENTATIVE_NODE_TYPE}:{p}" for p in positions], dtype=object)

        frames = []
        for result in results:
            rows = []
            for edge in EDGE_TYPES:
                keep = result.computation_edges[edge].numpy()
                edge_index = edge_index_dict[edge].cpu().numpy()[:, keep]
                rows.append(
                    pd.DataFrame(
                        {
                            "node": node_ids[result.node_position],
                            "source": label(edge[0], edge_index[0]),
                            "target": label(edge[2], edge_index[1]),
                            "importance": result.edge_mask[edge].numpy()[keep],
                            "edge_type": edge[1],
                        }
                    )
                )
            frame = pd.concat(rows, ignore_index=True).sort_values(
                "importance", ascending=False, kind="stable", ignore_index=True
            )
            frames.append(frame if self.top_k is None else frame.head(int(self.top_k)))
        columns_edges = ["node", "source", "target", "importance", "edge_type"]
        edges = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=columns_edges)
        return Explanation(feature_attributions=features, edge_attributions=edges)
