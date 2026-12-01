from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from efd.data import ExperimentData
from efd.evaluation.splits import stratified_folds
from efd.experiments.assembly import assemble_experiment_data, load_scenario
from efd.explainability import EXPLAINERS, create_explainer
from efd.explainability.gnn_explainer import GNNExplainerAdapter, computation_edges
from efd.models import create_detector
from efd.models.neural import EDGE_TYPES

GAT_PARAMS = {"hidden_channels": 4, "heads": 2, "num_layers": 2, "epochs": 6, "patience": 6}


@pytest.fixture(scope="module")
def graph_data(written_dir: Path) -> ExperimentData:
    scenario = load_scenario(written_dir)
    return assemble_experiment_data(scenario, "G1", {"transactional": {"round_multiple": 100}}, 0, True).data


@pytest.fixture(scope="module")
def detector(graph_data: ExperimentData):
    fold = stratified_folds(graph_data.y, 5, 0.2, 0)[0]
    return create_detector("gat", seed=3, **GAT_PARAMS).fit(graph_data, fold.train_idx, fold.val_idx)


def _node_with_edges(graph_data: ExperimentData) -> int:
    """Nodo con más aristas entrantes de factura, para que el subgrafo no sea trivial."""
    graph = graph_data.require_graph()
    degree = np.bincount(graph[EDGE_TYPES[0]].edge_index[1].numpy(), minlength=graph_data.n_nodes)
    return int(degree.argmax())


def _reference_subgraph(graph_data: ExperimentData, node: int) -> dict:
    """Aristas con destino a menos de 2 saltos hacia atrás del nodo, por fuerza bruta."""
    graph = graph_data.require_graph()
    near = {"taxpayer": {node}, "representative": set()}
    for edge in EDGE_TYPES:
        src, dst = graph[edge].edge_index.numpy()
        if edge[2] == "taxpayer":
            near[edge[0]] |= set(src[dst == node].tolist())
    return {edge: np.isin(graph[edge].edge_index[1].numpy(), sorted(near[edge[2]])) for edge in EDGE_TYPES}


def test_registered_and_creatable() -> None:
    assert "gnn_explainer" in EXPLAINERS.names()
    explainer = create_explainer("gnn_explainer", seed=1, epochs=5, lr=0.05, top_k=3)
    assert isinstance(explainer, GNNExplainerAdapter)
    assert (explainer.epochs, explainer.lr, explainer.top_k) == (5, 0.05, 3)


def test_computation_edges_match_brute_force(graph_data: ExperimentData) -> None:
    node = _node_with_edges(graph_data)
    graph = graph_data.require_graph()
    got = computation_edges({edge: graph[edge].edge_index for edge in EDGE_TYPES}, node, 2)
    expected = _reference_subgraph(graph_data, node)
    for edge in EDGE_TYPES:
        assert got[edge].dtype == torch.bool
        assert np.array_equal(got[edge].numpy(), expected[edge])
    assert sum(int(mask.sum()) for mask in got.values()) > 0


def test_edge_mask_has_subgraph_shape_and_is_zero_outside(graph_data: ExperimentData, detector) -> None:
    node = _node_with_edges(graph_data)
    result = GNNExplainerAdapter(seed=0, epochs=10).explain_node(detector, graph_data, node)
    graph = graph_data.require_graph()
    expected = _reference_subgraph(graph_data, node)
    assert result.node_position == node
    assert set(result.edge_mask) == set(EDGE_TYPES)
    for edge in EDGE_TYPES:
        mask = result.edge_mask[edge]
        assert mask.shape == (graph[edge].edge_index.shape[1],)
        assert mask.dtype == torch.float32 and mask.device.type == "cpu"
        assert np.array_equal(result.computation_edges[edge].numpy(), expected[edge])
        assert torch.all(mask[~result.computation_edges[edge]] == 0)
        assert torch.all((mask >= 0) & (mask <= 1))
    assert any(float(m.max()) > 0 for m in result.edge_mask.values())
    assert result.feature_mask.shape == (graph["taxpayer"].x.shape[1],)
    assert 0 <= result.predicted_probability <= 1


def test_same_seed_gives_identical_masks_and_other_seed_differs(graph_data: ExperimentData, detector) -> None:
    node = _node_with_edges(graph_data)
    adapter = GNNExplainerAdapter(seed=5, epochs=10)
    first = adapter.explain_node(detector, graph_data, node)
    again = adapter.explain_node(detector, graph_data, node)
    other = adapter.explain_node(detector, graph_data, node, seed=6)
    for edge in EDGE_TYPES:
        assert torch.equal(first.edge_mask[edge], again.edge_mask[edge])
    assert any(not torch.equal(first.edge_mask[e], other.edge_mask[e]) for e in EDGE_TYPES)


def test_explain_returns_company_and_representative_identifiers(graph_data: ExperimentData, detector) -> None:
    node = _node_with_edges(graph_data)
    explanation = GNNExplainerAdapter(seed=0, epochs=5).explain(detector, graph_data, [node, 0])
    features = explanation.feature_attributions
    assert list(features.index) == list(graph_data.node_ids[[node, 0]])
    assert list(features.columns) == list(graph_data.features.columns)

    edges = explanation.edge_attributions
    assert list(edges.columns) == ["node", "source", "target", "importance", "edge_type"]
    assert set(edges["edge_type"]) <= {"invoices", "invoiced_by", "represents", "represented_by"}
    ids = set(graph_data.node_ids)
    mine = edges[edges["node"] == graph_data.node_ids[node]]
    expected = sum(int(m.sum()) for m in _reference_subgraph(graph_data, node).values())
    assert len(mine) == expected
    assert list(mine["importance"]) == sorted(mine["importance"], reverse=True)
    for _, row in mine.iterrows():
        for end, kind in ((row["source"], "represents"), (row["target"], "represented_by")):
            if row["edge_type"] == kind:
                assert end.startswith("representative:")
            else:
                assert end in ids


def test_top_k_limits_edges_per_node(graph_data: ExperimentData, detector) -> None:
    node = _node_with_edges(graph_data)
    edges = (
        GNNExplainerAdapter(seed=0, epochs=5, top_k=3).explain(detector, graph_data, [node]).edge_attributions
    )
    assert len(edges) == 3


def test_requires_trained_graph_detector(graph_data: ExperimentData) -> None:
    mlp = create_detector("mlp", seed=0)
    with pytest.raises(TypeError, match="detector de grafo"):
        GNNExplainerAdapter(seed=0).explain_node(mlp, graph_data, 0)
