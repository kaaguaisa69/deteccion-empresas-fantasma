from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from efd.data import ExperimentData
from efd.evaluation.splits import stratified_folds
from efd.experiments.assembly import assemble_experiment_data, load_scenario
from efd.explainability import h3_technical
from efd.explainability.gnn_explainer import GNNExplainerAdapter, computation_edges
from efd.explainability.h3_technical import (
    ClassProbability,
    edge_auc,
    evaluate_alert,
    fidelity,
    jaccard_top_k,
    render,
    summarize,
    technical_criterion,
    true_pattern_edges,
)
from efd.graph.builder import (
    INVOICE_EDGE,
    INVOICE_REVERSE_EDGE,
    REPRESENTATION_EDGE,
    REPRESENTATION_REVERSE_EDGE,
)
from efd.models import create_detector
from efd.models.neural import EDGE_TYPES

# Grafo sintético: 0-2 anillo, 3-5 cadena, 6-7 fantasmas con representante compartido, 8-9 legítimos.
PATTERNS = np.array(["ring"] * 3 + ["chain"] * 3 + ["shared_representative"] * 2 + [None] * 2, dtype=object)
INVOICES = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (2, 8), (5, 9), (8, 9), (8, 4)]
# (representante, empresa): el representante 0 tiene los fantasmas 6 y 7 y al legítimo 8; el 1, solo a 6.
REPRESENTATIONS = [(0, 6), (0, 7), (0, 8), (1, 6), (1, 9)]


def _edge_index() -> dict:
    inv = torch.tensor(INVOICES).T
    rep = torch.tensor(REPRESENTATIONS).T
    return {
        INVOICE_EDGE: inv,
        INVOICE_REVERSE_EDGE: inv.flip(0),
        REPRESENTATION_EDGE: rep,
        REPRESENTATION_REVERSE_EDGE: rep.flip(0),
    }


def _true_edges(node: int) -> tuple[dict, dict, set]:
    edge_index = _edge_index()
    computation = computation_edges(edge_index, node, 2)
    truth = true_pattern_edges(edge_index, computation, node, PATTERNS)
    pairs = {
        (edge[1], *edge_index[edge][:, p].tolist())
        for edge in EDGE_TYPES
        for p in torch.nonzero(truth[edge]).flatten().tolist()
    }
    return computation, truth, pairs


def test_true_edges_of_a_ring() -> None:
    computation, truth, pairs = _true_edges(0)
    assert pairs == {
        ("invoices", 0, 1),
        ("invoices", 1, 2),
        ("invoices", 2, 0),
        ("invoiced_by", 1, 0),
        ("invoiced_by", 2, 1),
        ("invoiced_by", 0, 2),
    }
    assert not truth[REPRESENTATION_EDGE].any()
    assert all(bool(truth[e][computation[e].logical_not()].sum() == 0) for e in EDGE_TYPES)


def test_true_edges_of_a_chain_exclude_legitimate_neighbours() -> None:
    _, _, pairs = _true_edges(3)
    assert pairs == {("invoices", 3, 4), ("invoiced_by", 4, 3), ("invoiced_by", 5, 4)}


def test_true_edges_of_a_shared_representative() -> None:
    _, _, pairs = _true_edges(6)
    # Solo el representante 0 (dos fantasmas); sin el legítimo 8 ni el representante 1.
    assert pairs == {("represents", 0, 6), ("represented_by", 6, 0), ("represented_by", 7, 0)}


def test_true_edges_of_legitimate_node_are_empty() -> None:
    assert _true_edges(9)[2] == set()


def _mask_like(computation: dict, fill: float = 0.0) -> dict:
    return {e: torch.full((len(computation[e]),), fill) for e in EDGE_TYPES}


def test_edge_auc_perfect_and_constant() -> None:
    computation, truth, _ = _true_edges(0)
    perfect = {e: truth[e].float() for e in EDGE_TYPES}
    assert edge_auc(perfect, truth, computation) == 1.0
    assert edge_auc(_mask_like(computation, 0.3), truth, computation) == 0.5
    inverted = {e: 1 - truth[e].float() for e in EDGE_TYPES}
    assert edge_auc(inverted, truth, computation) == 0.0


def test_edge_auc_is_none_without_positives_or_negatives() -> None:
    computation, truth, _ = _true_edges(0)
    none = {e: torch.zeros_like(truth[e]) for e in EDGE_TYPES}
    assert edge_auc(_mask_like(computation, 0.1), none, computation) is None
    assert edge_auc(_mask_like(computation, 0.1), computation, computation) is None


def test_fidelity_plus_positive_when_supporting_edge_removed() -> None:
    computation = {e: torch.ones(3, dtype=torch.bool) for e in EDGE_TYPES}
    mask = _mask_like(computation, 0.1)
    mask[INVOICE_EDGE][0] = 0.9  # la arista más importante es la que sostiene la predicción

    def predict(keep: dict) -> float:
        return 0.9 if bool(keep[INVOICE_EDGE][0]) else 0.2

    plus, minus = fidelity(predict, mask, computation, k=1)
    assert plus == pytest.approx(0.7)
    assert minus == pytest.approx(0.0)


def test_jaccard_equal_and_disjoint_sets() -> None:
    computation = {e: torch.ones(4, dtype=torch.bool) for e in EDGE_TYPES}

    def mask_with(positions: list[int]) -> dict:
        mask = _mask_like(computation, 0.0)
        for p in positions:
            mask[INVOICE_EDGE][p] = 1.0
        return mask

    same = [mask_with([0, 1]), mask_with([0, 1]), mask_with([0, 1])]
    assert jaccard_top_k(same, computation, k=2) == 1.0
    assert jaccard_top_k([mask_with([0, 1]), mask_with([2, 3])], computation, k=2) == 0.0


def test_technical_criterion_met_and_not_met() -> None:
    high = np.linspace(0.75, 0.99, 20)
    result = technical_criterion(high)
    assert result["met"] and result["p_ok"] and result["mean_ok"]
    low = 0.6 + np.linspace(-0.05, 0.05, 20)
    result = technical_criterion(low)
    assert not result["met"] and result["p_ok"] and not result["mean_ok"]
    assert not technical_criterion([0.9])["met"]


def test_summarize_and_render_report_excluded_alerts() -> None:
    alerts = pd.DataFrame(
        {
            "node_id": ["E1", "E2", "E3", "E4", "E5"],
            "pattern": ["ring", "ring", "chain", "chain", "legitimo"],
            "is_true": [True, True, True, True, False],
            "auc": [0.9, 0.8, 0.95, None, None],
            "excluded": [None, None, None, "sin aristas negativas", None],
            "fidelity_plus": [0.1, 0.2, 0.3, 0.1, 0.0],
            "fidelity_minus": [0.0, 0.1, 0.0, 0.1, 0.2],
            "jaccard": [1.0, 0.5, 0.7, 0.9, 0.4],
        }
    )
    summary = summarize(alerts)
    assert summary["excluded"]["count"] == 1
    assert summary["excluded"]["alerts"][0]["node_id"] == "E4"
    assert summary["criterion"]["n_alerts"] == 3
    assert summary["auc_by_pattern"]["ring"]["mean"] == pytest.approx(0.85)
    text = render(summary)
    for expected in ("H3 técnico", "E4", "sin aristas negativas", "Fidelity+", "Jaccard", "Límites"):
        assert expected in text


GAT_PARAMS = {"hidden_channels": 4, "heads": 2, "num_layers": 2, "epochs": 6, "patience": 6}


@pytest.fixture(scope="module")
def graph_data(written_dir: Path) -> ExperimentData:
    scenario = load_scenario(written_dir)
    return assemble_experiment_data(scenario, "G1", {"transactional": {"round_multiple": 100}}, 0, True).data


@pytest.fixture(scope="module")
def detector(graph_data: ExperimentData):
    fold = stratified_folds(graph_data.y, 5, 0.2, 0)[0]
    return create_detector("gat", seed=3, **GAT_PARAMS).fit(graph_data, fold.train_idx, fold.val_idx)


def _busy_node(graph_data: ExperimentData) -> int:
    graph = graph_data.require_graph()
    return int(np.bincount(graph[INVOICE_EDGE].edge_index[1].numpy(), minlength=graph_data.n_nodes).argmax())


def test_class_probability_filters_edges_and_attributes(graph_data: ExperimentData, detector) -> None:
    node = _busy_node(graph_data)
    predict = ClassProbability(detector, graph_data, node)
    graph = graph_data.require_graph()
    full = {e: torch.ones(graph[e].edge_index.shape[1], dtype=torch.bool) for e in EDGE_TYPES}
    positive = float(detector.predict_proba(graph_data, [node])[0])
    expected = positive if predict.predicted_class == 1 else 1 - positive
    assert predict(full) == pytest.approx(expected, abs=1e-5)
    empty = {e: torch.zeros_like(m) for e, m in full.items()}
    assert 0.0 <= predict(empty) <= 1.0
    assert predict(empty) != pytest.approx(predict(full), abs=1e-9)


def test_evaluate_alert_with_real_explainer(graph_data: ExperimentData, detector) -> None:
    node = _busy_node(graph_data)
    patterns = np.array([None] * graph_data.n_nodes, dtype=object)
    explainer = GNNExplainerAdapter(seed=0, epochs=5)
    result = evaluate_alert(detector, graph_data, explainer, node, patterns, exact=False, seeds=(1, 2))
    assert result["auc"] is None and result["excluded"] is None
    assert set(result["top_edges"]) == {"1", "2"}
    assert 0.0 <= result["jaccard"] <= 1.0
    # Sin patrón, la alerta no tiene aristas verdaderas: se excluye e informa.
    excluded = evaluate_alert(detector, graph_data, explainer, node, patterns, exact=True, seeds=(1, 2))
    assert excluded["excluded"] == "sin aristas verdaderas" and excluded["auc"] is None


def test_evaluate_alert_excludes_when_all_edges_are_true(
    graph_data: ExperimentData, detector, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        h3_technical, "true_pattern_edges", lambda edge_index, computation, node, patterns: dict(computation)
    )
    patterns = np.array(["ring"] * graph_data.n_nodes, dtype=object)
    explainer = GNNExplainerAdapter(seed=0, epochs=5)
    node = _busy_node(graph_data)
    result = evaluate_alert(detector, graph_data, explainer, node, patterns, exact=True, seeds=(1,))
    assert result["excluded"] == "sin aristas negativas" and result["auc"] is None


def test_evaluate_alert_computes_auc_with_known_truth(
    graph_data: ExperimentData, detector, monkeypatch: pytest.MonkeyPatch
) -> None:
    def first_edge_only(edge_index, computation, node, patterns):
        truth = {e: torch.zeros_like(computation[e]) for e in EDGE_TYPES}
        truth[INVOICE_EDGE][torch.nonzero(computation[INVOICE_EDGE])[0]] = True
        return truth

    monkeypatch.setattr(h3_technical, "true_pattern_edges", first_edge_only)
    patterns = np.array(["ring"] * graph_data.n_nodes, dtype=object)
    node = _busy_node(graph_data)
    explainer = GNNExplainerAdapter(seed=0, epochs=5)
    result = evaluate_alert(detector, graph_data, explainer, node, patterns, exact=True, seeds=(1, 2))
    assert result["excluded"] is None and len(result["auc_by_seed"]) == 2
    assert 0.0 <= result["auc"] <= 1.0


def test_run_h3_technical_smoke_on_cpu(written_dir: Path, tmp_path: Path) -> None:
    summary = h3_technical.run_h3_technical(
        tmp_path, device="cpu", scenario=written_dir, max_per_pattern=2, max_false=2
    )
    assert (tmp_path / "h3_tecnico.md").exists() and (tmp_path / "h3_tecnico.json").exists()
    alerts = pd.read_parquet(tmp_path / "alertas.parquet")
    assert {"node_id", "pattern", "is_true", "auc", "jaccard", "top_edges"} <= set(alerts.columns)
    assert summary["context"]["explainer_seeds"] == [42, 43, 44]


def test_select_extra_false_takes_only_false_alerts_per_fold() -> None:
    y = np.array([0, 1] * 20)
    alert_idx = np.arange(40)
    chosen = h3_technical.select_extra_false(alert_idx, y, fold=1, max_per_fold=5)
    assert len(chosen) == 5 and (y[chosen] == 0).all() and (np.diff(chosen) > 0).all()
    again = h3_technical.select_extra_false(alert_idx, y, fold=1, max_per_fold=5)
    other = h3_technical.select_extra_false(alert_idx, y, fold=2, max_per_fold=5)
    assert (chosen == again).all() and not (chosen == other).all()
    expected = np.sort(np.random.default_rng(43).choice(np.arange(0, 40, 2), size=5, replace=False))
    assert (chosen == expected).all()
    # Con pocas falsas se toman todas.
    assert h3_technical.select_extra_false(np.array([0, 1, 2]), y, fold=3, max_per_fold=5).tolist() == [0, 2]


def test_run_extra_false_writes_only_material_file(written_dir: Path, tmp_path: Path) -> None:
    alerts = h3_technical.run_extra_false(tmp_path, written_dir, device="cpu", folds=(1, 2), max_per_fold=2)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["alertas_material.parquet"]
    read = pd.read_parquet(tmp_path / "alertas_material.parquet")
    assert list(read.columns) == [*h3_technical.ALERT_COLUMNS, "fold", "train_seed"]
    assert len(read) == len(alerts) and set(read["fold"]) <= {1, 2}
    assert (read["pattern"] == "legitimo").all() and not read["is_true"].any()
    assert read.groupby("fold").size().max() <= 2
    for raw in read["top_edges"]:
        assert set(json.loads(raw)) == {"42"}


def test_main_extra_false_does_not_run_main_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fail(*args, **kwargs):
        raise AssertionError("no debe repetir la evaluación principal")

    seen = {}

    def fake_extra(output, scenario, device, extra_seeds=()):
        seen.update(output=output, device=device)
        return pd.DataFrame({"node_id": ["a"]})

    monkeypatch.setattr(h3_technical, "run_h3_technical", fail)
    monkeypatch.setattr(h3_technical, "run_extra_false", fake_extra)
    h3_technical.main(["--extra-false", "--output", str(tmp_path), "--device", "cpu"])
    assert seen == {"output": tmp_path, "device": "cpu"}
