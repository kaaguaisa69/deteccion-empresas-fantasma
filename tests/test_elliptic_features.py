"""Pruebas de las variables estructurales y la vista tabular de Elliptic."""

from __future__ import annotations

import numpy as np
import torch

from efd.elliptic import EllipticData, temporal_split
from efd.elliptic_features import ELLIPTIC_STRUCTURAL_COLUMNS, build_tabular, structural_features
from efd.graph.structural import STRUCTURAL_COLUMNS


def _edges(pairs: list[tuple[int, int]]) -> torch.Tensor:
    return torch.tensor(pairs, dtype=torch.long).t().contiguous()


def _synthetic(extra_test_edge: bool = False) -> EllipticData:
    # Pasos 1 (entrenamiento), 31 (validación), 35 y 36 (prueba), 6 nodos por paso; nodos 5, 11, 17 y 23 aislados.
    steps = np.repeat([1, 31, 35, 36], 6)
    n = steps.size
    rng = np.random.default_rng(0)
    x = torch.as_tensor(rng.normal(size=(n, 165)), dtype=torch.float32)
    pairs = []
    for base in (0, 6, 12, 18):
        pairs += [(base, base + 1), (base + 1, base + 2), (base + 2, base), (base + 3, base + 4)]
    if extra_test_edge:
        pairs += [(18, 19), (19, 20), (20, 21), (21, 22)]
    y = np.array([0, 1, 0, 2, 1, 0] * 4)
    return EllipticData(x, _edges(pairs), y, steps)


def test_structural_columns_order_and_no_shared_representative():
    metrics = structural_features(_edges([(0, 1), (1, 2), (2, 0)]), 4, seed=1)
    expected = [c for c in STRUCTURAL_COLUMNS if c != "shared_representative_count"]
    assert list(metrics.columns) == expected == list(ELLIPTIC_STRUCTURAL_COLUMNS)
    assert len(metrics) == 4
    assert "shared_representative_count" not in metrics.columns


def test_isolated_node_core_and_scc():
    metrics = structural_features(_edges([(0, 1), (1, 2), (2, 0)]), 4, seed=1)
    assert metrics.loc[3, "core_number"] == 0
    assert metrics.loc[3, "scc_size"] == 1


def test_train_structural_unaffected_by_test_graph():
    split_a = temporal_split(_synthetic())
    split_b = temporal_split(_synthetic(extra_test_edge=True))
    train_a = structural_features(split_a.train.edge_index, split_a.train.x.shape[0], seed=3)
    train_b = structural_features(split_b.train.edge_index, split_b.train.x.shape[0], seed=3)
    test_a = structural_features(split_a.test.edge_index, split_a.test.x.shape[0], seed=3)
    test_b = structural_features(split_b.test.edge_index, split_b.test.x.shape[0], seed=3)
    assert train_a.equals(train_b)
    assert not test_a.equals(test_b)


def test_build_tabular_partitions_and_columns():
    data = _synthetic()
    split = temporal_split(data)
    plain = build_tabular(data, split, None)
    assert plain.data.features.shape[1] == 93
    structural = (
        structural_features(split.train.edge_index, split.train.x.shape[0], seed=0),
        structural_features(split.test.edge_index, split.test.x.shape[0], seed=0),
    )
    full = build_tabular(data, split, structural)
    assert full.data.features.shape[1] == 101
    assert list(full.data.features.columns[93:]) == list(ELLIPTIC_STRUCTURAL_COLUMNS)

    # solo etiquetados: 4 pasos × 5 etiquetados (0 o 1)
    assert full.data.n_nodes == 20
    assert set(full.data.labels.unique()) <= {0, 1}
    assert full.data.node_ids.is_unique

    steps = data.time_step[[int(i[2:]) for i in full.data.node_ids]]
    assert (steps[full.train_idx] <= 29).all()
    assert ((steps[full.val_idx] >= 30) & (steps[full.val_idx] <= 34)).all()
    assert (steps[full.test_idx] >= 35).all()
    assert len(full.train_idx) and len(full.val_idx) and len(full.test_idx)
    parts = [set(full.train_idx), set(full.val_idx), set(full.test_idx)]
    assert not (parts[0] & parts[1]) and not (parts[0] & parts[2]) and not (parts[1] & parts[2])
    assert sum(len(p) for p in parts) == full.data.n_nodes
    np.testing.assert_array_equal(full.test_step, steps[full.test_idx])
    # las variables locales coinciden con las del nodo global
    node = int(full.data.node_ids[0][2:])
    np.testing.assert_allclose(full.data.features.iloc[0, :93].to_numpy(), data.x[node, :93].numpy())


def test_self_loops_are_ignored() -> None:
    import torch

    from efd.elliptic_features import structural_features

    edges = torch.tensor([[0, 1, 1], [1, 0, 1]])
    frame = structural_features(edges, 3, seed=0)
    assert frame.shape[0] == 3 and not frame.isna().any().any()
