"""Evaluación técnica de H3: exactitud, fidelidad y estabilidad de GNNExplainer sobre las alertas del GAT G3.

Orden: ``python -m efd.explainability.h3_technical [--scenario data/synthetic/prev1_medio_s42]
[--output results/h3] [--device cuda] [--extra-false]``. Escribe ``h3_tecnico.md``, ``h3_tecnico.json`` y
``alertas.parquet``. Con ``--extra-false`` solo escribe ``alertas_material.parquet`` (falsas de las particiones 1 a 4).

Las partes puras (aristas verdaderas, AUC, fidelidad, Jaccard, criterio, informe) no dependen de los datos
reales y se prueban con grafos sintéticos. El subgrafo evaluado es el grafo de cómputo del nodo
(``computation_edges``); una arista y su inversa cuentan por separado y comparten etiqueta.
"""

from __future__ import annotations

import argparse
import itertools
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from efd.data import ExperimentData
from efd.evaluation.significance import paired_wilcoxon
from efd.evaluation.splits import stratified_folds
from efd.evaluation.threshold import binarize, create_threshold_policy
from efd.experiments.assembly import assemble_experiment_data, load_scenario
from efd.experiments.config import ExperimentConfig
from efd.explainability.gnn_explainer import EdgeType, GNNExplainerAdapter, NodeExplanation
from efd.graph.builder import (
    INVOICE_EDGE,
    INVOICE_REVERSE_EDGE,
    REPRESENTATION_EDGE,
    REPRESENTATION_REVERSE_EDGE,
)
from efd.models import create_detector
from efd.models.neural import EDGE_TYPES, HeteroGNNDetector

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs" / "experiments"
CONFIG_NAME = "gat_g3_v2_ajuste.yaml"
COMBINATION = 0
DEFAULT_SCENARIO = Path("data/synthetic/prev1_medio_s42")
DEFAULT_OUTPUT = Path("results/h3")
SEED = 42
FOLD = 0
EXPLAINER_SEEDS = (42, 43, 44)
EXPLAINER_PARAMS = {"epochs": 100, "lr": 0.01}
PATTERNS = ("ring", "chain", "shared_representative")
MAX_PER_PATTERN = 20
MAX_FALSE_ALERTS = 20
EXTRA_FOLDS = (1, 2, 3, 4)
MAX_FALSE_PER_FOLD = 8
ALERT_COLUMNS = (
    "node_id",
    "pattern",
    "is_true",
    "score",
    "auc",
    "auc_by_seed",
    "excluded",
    "fidelity_plus",
    "fidelity_minus",
    "jaccard",
    "top_edges",
)
TOP_K = 10
AUC_THRESHOLD = 0.70
ALPHA = 0.05

Masks = Mapping[EdgeType, torch.Tensor]


def _is_phantom(patterns: np.ndarray) -> np.ndarray:
    """Los fantasmas son los nodos con patrón no nulo (los legítimos tienen patrón nulo)."""
    return np.array(pd.notna(pd.Series(patterns, dtype=object)))


def true_pattern_edges(
    edge_index_dict: Mapping[EdgeType, torch.Tensor],
    computation: Masks,
    node_position: int,
    patterns: np.ndarray,
) -> dict[EdgeType, torch.Tensor]:
    """Aristas verdaderas del patrón de la alerta ``node_position`` dentro de su subgrafo.

    * ``ring`` y ``chain``: aristas de factura (cualquier sentido) dentro del subgrafo cuyos dos extremos
      son fantasmas del mismo patrón que el nodo.
    * ``shared_representative``: aristas de representación (``represents`` y ``represented_by``) dentro del
      subgrafo entre un representante del nodo que tiene al menos dos fantasmas y esos fantasmas (el nodo
      incluido).
    * Otro patrón (o nodo legítimo): ninguna arista verdadera.

    Devuelve, por tipo de arista, una máscara booleana ``(E_tipo,)`` en CPU.
    """
    patterns = np.asarray(patterns, dtype=object)
    phantom = _is_phantom(patterns)
    pattern = patterns[node_position] if phantom[node_position] else None
    truth = {edge: torch.zeros(edge_index_dict[edge].shape[1], dtype=torch.bool) for edge in EDGE_TYPES}
    if pattern in ("ring", "chain"):
        same = torch.as_tensor(phantom & (patterns == pattern))
        for edge in (INVOICE_EDGE, INVOICE_REVERSE_EDGE):
            src, dst = edge_index_dict[edge].cpu()
            truth[edge] = computation[edge].cpu() & same[src] & same[dst]
    elif pattern == "shared_representative":
        # (representante, empresa) de cada vínculo, en el sentido ``represents``.
        rep, tax = edge_index_dict[REPRESENTATION_EDGE].cpu()
        phantom_t = torch.as_tensor(phantom)
        phantoms_per_rep = torch.bincount(
            rep[phantom_t[tax]], minlength=int(rep.max()) + 1 if rep.numel() else 0
        )
        of_node = torch.unique(rep[tax == node_position])
        chosen = of_node[phantoms_per_rep[of_node] >= 2] if of_node.numel() else of_node
        link_ok = torch.isin(rep, chosen) & phantom_t[tax]
        truth[REPRESENTATION_EDGE] = computation[REPRESENTATION_EDGE].cpu() & link_ok
        truth[REPRESENTATION_REVERSE_EDGE] = computation[REPRESENTATION_REVERSE_EDGE].cpu() & link_ok
    return truth


def edge_auc(edge_mask: Masks, truth: Masks, computation: Masks) -> float | None:
    """AUC (ROC) de la máscara de aristas contra las aristas verdaderas, dentro del subgrafo.

    Devuelve ``None`` si el subgrafo no tiene aristas verdaderas o no tiene negativas.
    """
    scores, labels = [], []
    for edge in EDGE_TYPES:
        inside = computation[edge].cpu().bool()
        scores.append(edge_mask[edge].cpu()[inside].numpy().astype(np.float64))
        labels.append(truth[edge].cpu().bool()[inside].numpy())
    y = np.concatenate(labels)
    if y.sum() == 0 or y.sum() == y.size:
        return None
    return float(roc_auc_score(y, np.concatenate(scores)))


def top_edges(edge_mask: Masks, computation: Masks, k: int = TOP_K) -> dict[EdgeType, torch.Tensor]:
    """Las ``k`` aristas del subgrafo con mayor importancia (empates por orden), como máscaras booleanas."""
    entries = [
        (edge, int(position), float(edge_mask[edge][position]))
        for edge in EDGE_TYPES
        for position in torch.nonzero(computation[edge].cpu()).flatten().tolist()
    ]
    entries.sort(key=lambda item: -item[2])  # estable: los empates conservan el orden de tipo y posición
    chosen = {edge: torch.zeros(len(computation[edge]), dtype=torch.bool) for edge in EDGE_TYPES}
    for edge, position, _ in entries[:k]:
        chosen[edge][position] = True
    return chosen


def _edge_set(selection: Masks) -> set[tuple[EdgeType, int]]:
    return {(edge, int(p)) for edge in EDGE_TYPES for p in torch.nonzero(selection[edge]).flatten().tolist()}


def jaccard_top_k(edge_masks: Sequence[Masks], computation: Masks, k: int = TOP_K) -> float:
    """Jaccard medio entre los conjuntos de las ``k`` aristas principales de cada par de máscaras."""
    sets = [_edge_set(top_edges(mask, computation, k)) for mask in edge_masks]
    values = []
    for a, b in itertools.combinations(sets, 2):
        union = a | b
        values.append(len(a & b) / len(union) if union else 1.0)
    return float(np.mean(values)) if values else float("nan")


class ClassProbability:
    """Probabilidad de la clase que el modelo predice (umbral 0,5, como el explicador) sobre un subgrafo.

    ``self(keep)`` recibe, por tipo de arista, una máscara booleana de las aristas que se conservan, y
    devuelve la probabilidad de esa clase para el nodo. Las máscaras filtran por igual ``edge_index`` y
    ``edge_attr`` de cada tipo.
    """

    def __init__(self, detector: HeteroGNNDetector, data: ExperimentData, node_position: int) -> None:
        if detector.network is None:
            raise RuntimeError("El detector no está entrenado.")
        self.detector = detector
        self.node_position = int(node_position)
        self.inputs = detector._to_device(detector._inputs(data))
        full = {edge: torch.ones(self.inputs[1][edge].shape[1], dtype=torch.bool) for edge in EDGE_TYPES}
        self.predicted_class = int(self._positive_probability(full) >= 0.5)

    def _positive_probability(self, keep: Masks) -> float:
        x_dict, edge_index_dict, edge_attr_dict = self.inputs
        device = self.detector.device
        index = {edge: edge_index_dict[edge][:, keep[edge].to(device)] for edge in EDGE_TYPES}
        attr = (
            None
            if edge_attr_dict is None
            else {edge: tensor[keep[edge].to(device)] for edge, tensor in edge_attr_dict.items()}
        )
        network = self.detector.network
        network.eval()
        with torch.no_grad():
            logit = network(x_dict, index, attr)[self.node_position]
        return float(torch.sigmoid(logit))

    def __call__(self, keep: Masks) -> float:
        positive = self._positive_probability(keep)
        return positive if self.predicted_class == 1 else 1.0 - positive


def fidelity(
    predict: Callable[[Masks], float], edge_mask: Masks, computation: Masks, k: int = TOP_K
) -> tuple[float, float]:
    """``(fidelity+, fidelity-)`` con el conjunto explicativo de las ``k`` aristas principales (amara2022).

    ``fidelity+ = p(G) - p(G sin esas aristas)``; ``fidelity- = p(G) - p(G con solo esas aristas)``, donde
    las aristas del subgrafo fuera del conjunto se eliminan. ``predict`` evalúa la probabilidad de la clase
    predicha dado el conjunto de aristas que se conserva.
    """
    selected = top_edges(edge_mask, computation, k)
    full = {edge: torch.ones(len(computation[edge]), dtype=torch.bool) for edge in EDGE_TYPES}
    p_full = predict(full)
    without = {edge: ~selected[edge] for edge in EDGE_TYPES}
    only = {edge: selected[edge] | ~computation[edge].cpu().bool() for edge in EDGE_TYPES}
    return p_full - predict(without), p_full - predict(only)


def _readable(selection: Masks, edge_index_dict: Mapping[EdgeType, torch.Tensor]) -> list[list[Any]]:
    """Aristas como ``[tipo, posición origen, posición destino]`` para guardar en la tabla de alertas."""
    rows = []
    for edge in EDGE_TYPES:
        for position in torch.nonzero(selection[edge]).flatten().tolist():
            src, dst = edge_index_dict[edge][:, position].tolist()
            rows.append([edge[1], src, dst])
    return rows


def evaluate_alert(
    detector: HeteroGNNDetector,
    data: ExperimentData,
    explainer: GNNExplainerAdapter,
    node_position: int,
    patterns: np.ndarray,
    exact: bool,
    seeds: Sequence[int] = EXPLAINER_SEEDS,
    k: int = TOP_K,
) -> dict[str, Any]:
    """Explica una alerta con cada semilla y calcula exactitud (si ``exact``), fidelidad y estabilidad.

    El AUC de la alerta es el promedio de sus AUC por semilla. Si ``exact`` y el subgrafo no tiene aristas
    verdaderas o no tiene negativas, ``auc`` es ``None`` y ``excluded`` dice por qué.
    """
    explanations: list[NodeExplanation] = [
        explainer.explain_node(detector, data, node_position, seed=seed) for seed in seeds
    ]
    computation = explanations[0].computation_edges
    edge_index_dict = detector._inputs(data)[1]
    predict = ClassProbability(detector, data, node_position)
    aucs: list[float] = []
    excluded: str | None = None
    if exact:
        truth = true_pattern_edges(edge_index_dict, computation, node_position, patterns)
        n_true = int(sum(int((truth[e] & computation[e]).sum()) for e in EDGE_TYPES))
        n_all = int(sum(int(computation[e].sum()) for e in EDGE_TYPES))
        if n_true == 0:
            excluded = "sin aristas verdaderas"
        elif n_true == n_all:
            excluded = "sin aristas negativas"
        else:
            aucs = [edge_auc(e.edge_mask, truth, computation) for e in explanations]  # type: ignore[misc]
    fids = [fidelity(predict, e.edge_mask, computation, k) for e in explanations]
    return {
        "node_position": int(node_position),
        "predicted_probability": explanations[0].predicted_probability,
        "n_computation_edges": int(sum(int(computation[e].sum()) for e in EDGE_TYPES)),
        "auc_by_seed": aucs,
        "auc": float(np.mean(aucs)) if aucs else None,
        "excluded": excluded,
        "fidelity_plus": float(np.mean([f[0] for f in fids])),
        "fidelity_minus": float(np.mean([f[1] for f in fids])),
        "jaccard": jaccard_top_k([e.edge_mask for e in explanations], computation, k),
        "top_edges": {
            str(seed): _readable(top_edges(e.edge_mask, computation, k), edge_index_dict)
            for seed, e in zip(seeds, explanations, strict=True)
        },
    }


def technical_criterion(aucs: Sequence[float]) -> dict[str, Any]:
    """Criterio técnico de H3: media ≥ 0,70 y Wilcoxon contra 0,5 con p < 0,05 y media a favor."""
    values = np.asarray(list(aucs), dtype=float)
    n = int(values.size)
    mean = float(values.mean()) if n else float("nan")
    p_value = paired_wilcoxon(values, np.full(n, 0.5))["p_value"] if n >= 2 else None
    mean_ok = n > 0 and mean >= AUC_THRESHOLD
    p_ok = p_value is not None and p_value < ALPHA
    favor = n > 0 and mean > 0.5
    return {
        "n_alerts": n,
        "mean_auc": mean,
        "median_auc": float(np.median(values)) if n else float("nan"),
        "wilcoxon_p_value": p_value,
        "mean_threshold": AUC_THRESHOLD,
        "alpha": ALPHA,
        "mean_ok": bool(mean_ok),
        "p_ok": bool(p_ok),
        "in_favor": bool(favor),
        "met": bool(mean_ok and p_ok and favor),
    }


def summarize(alerts: pd.DataFrame) -> dict[str, Any]:
    """Resume la tabla de alertas explicadas: criterio, AUC por patrón, excluidas, fidelidad y Jaccard.

    ``alerts`` tiene las columnas ``node_id``, ``pattern``, ``is_true``, ``auc``, ``excluded``,
    ``fidelity_plus``, ``fidelity_minus`` y ``jaccard``.
    """
    exact = alerts[alerts["is_true"]]
    scored = exact[exact["auc"].notna()]
    excluded = exact[exact["excluded"].notna()]

    def by_pattern(column: str, frame: pd.DataFrame) -> dict[str, dict[str, float | int]]:
        return {
            str(pattern): {"mean": float(group[column].mean()), "n": int(group[column].notna().sum())}
            for pattern, group in frame.groupby("pattern")
        }

    def descriptive(column: str) -> dict[str, Any]:
        return {"global": float(alerts[column].mean()), "by_pattern": by_pattern(column, alerts)}

    return {
        "criterion": technical_criterion(scored["auc"].to_list()),
        "auc_by_pattern": by_pattern("auc", scored),
        "n_true_alerts": int(len(exact)),
        "n_false_alerts": int((~alerts["is_true"]).sum()),
        "excluded": {
            "count": int(len(excluded)),
            "alerts": [
                {"node_id": str(row.node_id), "pattern": str(row.pattern), "reason": str(row.excluded)}
                for row in excluded.itertuples()
            ],
        },
        "fidelity_plus": descriptive("fidelity_plus"),
        "fidelity_minus": descriptive("fidelity_minus"),
        "jaccard": descriptive("jaccard"),
    }


def _fmt(value: float | None, digits: int = 3) -> str:
    return "n/d" if value is None or value != value else f"{value:.{digits}f}".replace(".", ",")


def render(summary: Mapping[str, Any], context: Mapping[str, Any] | None = None) -> str:
    """Informe en Markdown de la evaluación técnica de H3."""
    criterion = summary["criterion"]
    decision = "H3 técnico se cumple" if criterion["met"] else "H3 técnico no se cumple"
    lines = ["# Evaluación técnica de H3", "", f"**Decisión: {decision}.**", ""]
    if context:
        lines += [f"- {key}: {value}" for key, value in context.items()] + [""]
    lines += [
        "## Criterio técnico (exactitud de la explicación)",
        "",
        f"- Alertas verdaderas evaluadas (con AUC): {criterion['n_alerts']}",
        f"- Media de los AUC por alerta: {_fmt(criterion['mean_auc'])} (umbral {_fmt(AUC_THRESHOLD, 2)}): "
        f"{'cumple' if criterion['mean_ok'] else 'no cumple'}",
        f"- Mediana de los AUC por alerta: {_fmt(criterion['median_auc'])}",
        f"- Wilcoxon de rangos con signo contra 0,5 (bilateral): p = {_fmt(criterion['wilcoxon_p_value'], 4)} "
        f"(alfa {_fmt(ALPHA, 2)}): {'cumple' if criterion['p_ok'] else 'no cumple'}",
        f"- Media a favor (mayor que 0,5): {'sí' if criterion['in_favor'] else 'no'}",
        "",
        "## AUC medio por patrón (descriptivo)",
        "",
        "| Patrón | Alertas | AUC medio |",
        "|---|---|---|",
    ]
    lines += [
        f"| {pattern} | {item['n']} | {_fmt(item['mean'])} |"
        for pattern, item in summary["auc_by_pattern"].items()
    ]
    excluded = summary["excluded"]
    lines += ["", "## Alertas excluidas de la exactitud", "", f"Total: {excluded['count']}."]
    lines += [f"- {a['node_id']} ({a['pattern']}): {a['reason']}" for a in excluded["alerts"]]
    for key, title in (
        ("fidelity_plus", "Fidelity+"),
        ("fidelity_minus", "Fidelity−"),
        ("jaccard", "Jaccard"),
    ):
        block = summary[key]
        heading = (
            "## Estabilidad: Jaccard de las 10 aristas principales entre semillas del explicador"
            if key == "jaccard"
            else f"## {title} (descriptivo)"
        )
        lines += [
            "",
            heading,
            "",
            f"Media global: {_fmt(block['global'])}.",
            "",
            "| Patrón | Media |",
            "|---|---|",
        ]
        lines += [f"| {pattern} | {_fmt(item['mean'])} |" for pattern, item in block["by_pattern"].items()]
    lines += [
        "",
        "## Límites",
        "",
        "- Las alertas no son independientes: comparten entrenamiento y vecindarios, por lo que el valor p "
        "es aproximado.",
        "- Una sola partición (pliegue 0, semilla 42) y un solo modelo entrenado.",
        "- La estabilidad mide semillas del explicador sobre un mismo modelo entrenado, no semillas de "
        "entrenamiento.",
        "- Las alertas del patrón `isolated_emitter` no tienen aristas de patrón y quedan fuera de la "
        "exactitud; las alertas falsas se explican sin exactitud.",
        "",
    ]
    return "\n".join(lines)


def _sample(candidates: np.ndarray, rng: np.random.Generator, size: int) -> np.ndarray:
    """Hasta ``size`` elementos al azar (todos si hay menos), en orden creciente."""
    if candidates.size <= size:
        return np.sort(candidates)
    return np.sort(rng.choice(candidates, size=size, replace=False))


def _fit_and_alerts(
    config: ExperimentConfig, params: Mapping[str, Any], data: ExperimentData, fold: Any, seed: int = SEED
) -> tuple[HeteroGNNDetector, float, np.ndarray, dict[int, float]]:
    """Entrena el GAT en la partición, elige el umbral en validación y devuelve las alertas de prueba.

    Devuelve ``(detector, umbral, posiciones de las alertas, puntuación por posición de prueba)``.
    """
    detector = create_detector(config.model_name, seed=seed, **params)
    detector.fit(data, fold.train_idx, fold.val_idx)
    threshold_params = dict(config.threshold)
    policy = create_threshold_policy(threshold_params.pop("strategy"), **threshold_params)
    threshold = policy.select(data.y[fold.val_idx], detector.predict_proba(data, fold.val_idx))
    scores = detector.predict_proba(data, fold.test_idx)
    alert_idx = fold.test_idx[binarize(scores, threshold) == 1]
    return (
        detector,
        float(threshold),
        alert_idx,
        dict(zip(fold.test_idx.tolist(), scores.tolist(), strict=True)),
    )


def _alert_row(
    detector: HeteroGNNDetector,
    data: ExperimentData,
    explainer: GNNExplainerAdapter,
    patterns: np.ndarray,
    position: int,
    is_true: bool,
    score: float,
    seeds: Sequence[int] = EXPLAINER_SEEDS,
) -> dict[str, Any]:
    """Explica una alerta y la devuelve como fila de la tabla de alertas."""
    result = evaluate_alert(detector, data, explainer, position, patterns, exact=is_true, seeds=seeds)
    return {
        "node_id": str(data.node_ids[position]),
        "pattern": str(patterns[position]) if is_true else "legitimo",
        "is_true": is_true,
        "score": score,
        "auc": result["auc"],
        "auc_by_seed": json.dumps(result["auc_by_seed"]),
        "excluded": result["excluded"],
        "fidelity_plus": result["fidelity_plus"],
        "fidelity_minus": result["fidelity_minus"],
        "jaccard": result["jaccard"],
        "top_edges": json.dumps(result["top_edges"]),
    }


def run_h3_technical(
    output: Path = DEFAULT_OUTPUT,
    device: str = "cuda",
    scenario: Path = DEFAULT_SCENARIO,
    max_per_pattern: int = MAX_PER_PATTERN,
    max_false: int = MAX_FALSE_ALERTS,
) -> dict[str, Any]:
    """Entrena el GAT, selecciona y explica las alertas y escribe ``h3_tecnico.{md,json}`` y ``alertas.parquet``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig.load(CONFIGS_DIR / CONFIG_NAME)
    params = {**config.model_params, **config.model_grid[COMBINATION], "device": device}
    assembled = assemble_experiment_data(
        load_scenario(Path(scenario)), config.feature_set, config.feature_params, SEED, True
    )
    data, patterns = assembled.data, assembled.patterns
    fold = stratified_folds(data.y, config.n_splits, config.val_size, SEED)[FOLD]
    detector, threshold, alert_idx, score_of = _fit_and_alerts(config, params, data, fold)

    rng = np.random.default_rng(42)
    y = data.y
    chosen: list[tuple[int, bool]] = []
    for pattern in PATTERNS:
        candidates = alert_idx[(y[alert_idx] == 1) & (patterns[alert_idx] == pattern)]
        chosen += [(int(i), True) for i in _sample(candidates, rng, max_per_pattern)]
    false_candidates = alert_idx[y[alert_idx] == 0]
    chosen += [(int(i), False) for i in _sample(false_candidates, rng, max_false)]

    explainer = GNNExplainerAdapter(seed=EXPLAINER_SEEDS[0], **EXPLAINER_PARAMS)
    rows = [
        _alert_row(detector, data, explainer, patterns, position, is_true, score_of[position])
        for position, is_true in chosen
    ]
    alerts = pd.DataFrame(rows)
    alerts.to_parquet(output / "alertas.parquet", index=False)

    summary = summarize(alerts)
    summary["context"] = {
        "scenario": str(scenario),
        "seed": SEED,
        "fold": FOLD,
        "model_params": params,
        "threshold": float(threshold),
        "explainer_seeds": list(EXPLAINER_SEEDS),
        "explainer_params": EXPLAINER_PARAMS,
        "n_alerts_total": int(alert_idx.size),
        "max_per_pattern": max_per_pattern,
        "max_false_alerts": max_false,
    }
    context = {
        "Escenario": str(scenario),
        "Modelo": f"GAT G3, combinación {COMBINATION}, semilla {SEED}, pliegue {FOLD}, dispositivo {device}",
        "Umbral (max_f1 en validación)": _fmt(float(threshold), 4),
        "Alertas en prueba": int(alert_idx.size),
        "Alertas explicadas": f"{len(rows)} (hasta {max_per_pattern} verdaderas por patrón y "
        f"{max_false} falsas, al azar con semilla 42)",
        "Semillas del explicador": ", ".join(map(str, EXPLAINER_SEEDS)),
    }
    (output / "h3_tecnico.md").write_text(render(summary, context), encoding="utf-8")
    (output / "h3_tecnico.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
    )
    return summary


def select_extra_false(
    alert_idx: np.ndarray, y: np.ndarray, fold: int, max_per_fold: int = MAX_FALSE_PER_FOLD, seed: int = SEED
) -> np.ndarray:
    """Alertas falsas de una partición: todas si hay ``max_per_fold`` o menos, si no al azar con ``42 + fold``."""
    alert_idx = np.asarray(alert_idx)
    candidates = alert_idx[y[alert_idx] == 0]
    return _sample(candidates, np.random.default_rng(seed + fold), max_per_fold)


def run_extra_false(
    output: Path = DEFAULT_OUTPUT,
    scenario: Path = DEFAULT_SCENARIO,
    device: str = "cuda",
    folds: Sequence[int] = EXTRA_FOLDS,
    max_per_fold: int = MAX_FALSE_PER_FOLD,
    extra_seeds: Sequence[int] = (),
) -> pd.DataFrame:
    """Agrega alertas falsas de otras particiones para el material de los contadores.

    Mismo GAT (combinación 0, semilla 42) entrenado en cada partición, con el umbral ``max_f1`` de su
    validación; las falsas se explican solo con la semilla 42. Con ``extra_seeds`` se entrena además el GAT
    con esas semillas de entrenamiento en las particiones 0 a ``n_splits - 1`` de cada una (columna
    ``train_seed``). Escribe ``alertas_material.parquet`` con el
    esquema de ``alertas.parquet`` más la columna ``fold``; no toca ``h3_tecnico.*`` ni ``alertas.parquet``.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    config = ExperimentConfig.load(CONFIGS_DIR / CONFIG_NAME)
    params = {**config.model_params, **config.model_grid[COMBINATION], "device": device}
    explainer = GNNExplainerAdapter(seed=EXPLAINER_SEEDS[0], **EXPLAINER_PARAMS)
    runs = [(SEED, fold_number) for fold_number in folds]
    runs += [
        (train_seed, fold_number) for train_seed in extra_seeds for fold_number in range(config.n_splits)
    ]
    rows: list[dict[str, Any]] = []
    for train_seed in dict.fromkeys(seed for seed, _ in runs):
        assembled = assemble_experiment_data(
            load_scenario(Path(scenario)), config.feature_set, config.feature_params, train_seed, True
        )
        data, patterns = assembled.data, assembled.patterns
        all_folds = stratified_folds(data.y, config.n_splits, config.val_size, train_seed)
        for _, fold_number in (run for run in runs if run[0] == train_seed):
            detector, _, alert_idx, score_of = _fit_and_alerts(
                config, params, data, all_folds[fold_number], train_seed
            )
            for position in select_extra_false(alert_idx, data.y, fold_number, max_per_fold, train_seed):
                row = _alert_row(
                    detector,
                    data,
                    explainer,
                    patterns,
                    int(position),
                    False,
                    score_of[int(position)],
                    (SEED,),
                )
                rows.append({**row, "fold": int(fold_number), "train_seed": int(train_seed)})
    alerts = pd.DataFrame(rows, columns=[*ALERT_COLUMNS, "fold", "train_seed"])
    alerts.to_parquet(output / "alertas_material.parquet", index=False)
    return alerts


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluación técnica de H3 (GNNExplainer sobre GAT G3).")
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--extra-false",
        action="store_true",
        help="solo agrega alertas falsas de las particiones 1 a 4 (alertas_material.parquet)",
    )
    parser.add_argument(
        "--extra-seeds",
        type=int,
        nargs="*",
        default=[],
        help="con --extra-false, semillas de entrenamiento adicionales (todas sus particiones)",
    )
    args = parser.parse_args(argv)
    if args.extra_false:
        alerts = run_extra_false(args.output, args.scenario, args.device, extra_seeds=args.extra_seeds)
        print(
            f"{len(alerts)} alertas falsas adicionales escritas en {args.output / 'alertas_material.parquet'}"
        )
        return
    summary = run_h3_technical(args.output, args.device, args.scenario)
    decision = "se cumple" if summary["criterion"]["met"] else "no se cumple"
    print(f"H3 técnico {decision}. Escrito en {args.output}")


if __name__ == "__main__":
    main()
