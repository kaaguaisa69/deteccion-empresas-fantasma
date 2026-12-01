"""Variables estructurales y vista tabular de Elliptic (modelos G1 y G2)."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx
import numpy as np
import pandas as pd
import torch

from efd.data import ExperimentData
from efd.elliptic import TRAIN_LAST_STEP, EllipticData, EllipticSplit, select_local
from efd.graph.structural import STRUCTURAL_COLUMNS, StructuralMetricsCalculator

# Elliptic no tiene representantes legales: se omite la última columna estructural.
ELLIPTIC_STRUCTURAL_COLUMNS = tuple(c for c in STRUCTURAL_COLUMNS if c != "shared_representative_count")


@dataclass
class TabularSplit:
    """Vista tabular de los nodos etiquetados y sus particiones (posiciones en ``data.features``)."""

    data: ExperimentData
    train_idx: np.ndarray
    val_idx: np.ndarray
    test_idx: np.ndarray
    test_step: np.ndarray


def structural_features(edge_index: torch.Tensor, num_nodes: int, seed: int) -> pd.DataFrame:
    """Ocho métricas estructurales, una fila por nodo en el orden ``0..num_nodes-1``.

    Se usa un ``DiGraph`` sin atributos de arista (PageRank y comunidades sin ponderar), con todos los
    nodos aunque estén aislados, y sin representantes. Los lazos propios se eliminan.
    """
    graph = nx.DiGraph()
    graph.add_nodes_from(range(num_nodes))
    source, target = edge_index.numpy()
    graph.add_edges_from(zip(source.tolist(), target.tolist(), strict=True))
    graph.remove_edges_from(list(nx.selfloop_edges(graph)))  # core_number no admite lazos propios
    representatives = pd.DataFrame({"representative_id": [], "taxpayer_id": []})
    metrics = StructuralMetricsCalculator(seed).compute(graph, representatives)
    return metrics[list(ELLIPTIC_STRUCTURAL_COLUMNS)].reset_index(drop=True)


def build_tabular(
    data: EllipticData,
    split: EllipticSplit,
    structural: tuple[pd.DataFrame, pd.DataFrame] | None,
) -> TabularSplit:
    """Tabla de los nodos etiquetados: 93 variables locales y, si hay ``structural``, las 8 estructurales.

    ``structural`` es (estructurales del subgrafo de entrenamiento, del de prueba), con filas en el orden de
    ``split.train.x`` y ``split.test.x``. Filas: entrenamiento (pasos ≤ 29), validación (30–34) y prueba
    (≥ 35), en ese orden; índice ``tx<índice global del nodo>``.
    """
    step = data.time_step
    train_nodes = np.flatnonzero(step <= TRAIN_LAST_STEP)
    test_nodes = np.flatnonzero(step > TRAIN_LAST_STEP)
    train, test = split.train, split.test
    assert train.val_idx is not None

    local_rows = [train.idx, train.val_idx]
    glob = np.concatenate([train_nodes[train.idx], train_nodes[train.val_idx], test_nodes[test.idx]])
    labels = np.concatenate([train.y[train.idx], train.y[train.val_idx], test.y[test.idx]])

    local = select_local(data.x).numpy()[glob]
    features = pd.DataFrame(local, columns=[f"local_{i}" for i in range(local.shape[1])])
    if structural is not None:
        struct_train, struct_test = structural
        rows = pd.concat(
            [struct_train.iloc[local_rows[0]], struct_train.iloc[local_rows[1]], struct_test.iloc[test.idx]]
        ).reset_index(drop=True)
        features = pd.concat([features, rows[list(ELLIPTIC_STRUCTURAL_COLUMNS)]], axis=1)
    index = pd.Index([f"tx{node}" for node in glob])
    features.index = index

    n_train, n_val, n_test = len(train.idx), len(train.val_idx), len(test.idx)
    positions = np.arange(n_train + n_val + n_test)
    return TabularSplit(
        ExperimentData(features, pd.Series(labels.astype(np.int64), index=index)),
        positions[:n_train],
        positions[n_train : n_train + n_val],
        positions[n_train + n_val :],
        step[test_nodes[test.idx]],
    )
