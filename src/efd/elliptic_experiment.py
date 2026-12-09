"""Corrida de un modelo sobre Elliptic para una semilla: selección de combinación, umbral y métricas.

Protocolo (ver ``efd.elliptic``): entrenamiento = etiquetados de los pasos 1–29, validación = etiquetados de
los pasos 30–34, prueba = etiquetados de los pasos 35–49. De las combinaciones de ``model.grid`` se elige la de
mayor AUC-PR de validación (empates por el índice menor; una combinación con ``oom`` no es elegible), el umbral
es ``max_f1`` en validación y las métricas de la clase ilícita se calculan en todo el conjunto de prueba y en
cada paso de prueba. Un archivo por (modelo, semilla): si existe y su commit coincide se salta.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from efd.elliptic import (
    TRAIN_LAST_STEP,
    EllipticData,
    EllipticFit,
    EllipticSplit,
    fit_gnn,
    load_elliptic,
    predict_test,
    temporal_split,
)
from efd.elliptic_features import (
    ELLIPTIC_STRUCTURAL_COLUMNS,
    TabularSplit,
    build_tabular,
    structural_features,
)
from efd.evaluation.metrics import auc_pr, compute_metrics
from efd.evaluation.threshold import create_threshold_policy
from efd.experiments.config import ExperimentConfig
from efd.models import create_detector
from efd.models.neural import signed_log1p
from efd.reproducibility import git_state

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs" / "experiments"
DEFAULT_ROOT = Path("data/elliptic")
DEFAULT_OUTPUT = Path("results/elliptic")
DEFAULT_SEEDS = (42, 43, 44)
GNN_CONV = {"graphsage": "sage", "gat": "gat"}
OutOfMemory = getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError)


@dataclass(frozen=True)
class ModelSpec:
    """Modelo de la corrida: YAML de ajuste, grupo de variables (G1, G2, G3) y tipo (tabular, mlp, gnn)."""

    yaml: str
    group: str
    kind: str


MODEL_SPECS: dict[str, ModelSpec] = {
    "RF G1": ModelSpec("rf_g1_v2_ajuste.yaml", "G1", "tabular"),
    "XGBoost G1": ModelSpec("xgb_g1_v2_ajuste.yaml", "G1", "tabular"),
    "MLP G1": ModelSpec("mlp_g1_v2_ajuste.yaml", "G1", "mlp"),
    "RF G2": ModelSpec("rf_g2_v2_ajuste.yaml", "G2", "tabular"),
    "XGBoost G2": ModelSpec("xgb_g2_v2_ajuste.yaml", "G2", "tabular"),
    "GraphSAGE G3": ModelSpec("sage_g3_v2_ajuste.yaml", "G3", "gnn"),
    "GAT G3": ModelSpec("gat_g3_v2_ajuste.yaml", "G3", "gnn"),
}


def run_path(output: Path, label: str, seed: int) -> Path:
    """Archivo JSON de la corrida de (modelo, semilla)."""
    return Path(output) / "runs" / label.replace(" ", "") / f"seed_{seed}.json"


def is_done(path: Path, commit: str | None) -> bool:
    """``True`` si la corrida ya existe con el mismo commit.

    Raises:
        RuntimeError: si existe pero con otro commit (no se mezclan commits en una misma corrida).
    """
    if not path.exists():
        return False
    saved = json.loads(path.read_text(encoding="utf-8")).get("commit")
    if saved != commit:
        raise RuntimeError(f"{path} se hizo con el commit {saved}, no con {commit}; no se mezclan commits.")
    return True


def _structural(split: EllipticSplit, seed: int, output: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Estructurales de los subgrafos de entrenamiento y de prueba, con caché por semilla."""
    cache = Path(output) / "features" / f"seed_{seed}.parquet"
    sizes = {"train": split.train.x.shape[0], "test": split.test.x.shape[0]}
    columns = list(ELLIPTIC_STRUCTURAL_COLUMNS)
    if cache.exists():
        table = pd.read_parquet(cache)
        parts = {
            part: table[table["part"] == part].sort_values("node")[columns].reset_index(drop=True)
            for part in sizes
        }
        if all(len(parts[part]) == sizes[part] for part in sizes):
            return parts["train"], parts["test"]
    parts = {
        "train": structural_features(split.train.edge_index, sizes["train"], seed),
        "test": structural_features(split.test.edge_index, sizes["test"], seed),
    }
    table = pd.concat(
        [part_frame.assign(part=part, node=np.arange(len(part_frame))) for part, part_frame in parts.items()],
        ignore_index=True,
    )
    cache.parent.mkdir(parents=True, exist_ok=True)
    table.to_parquet(cache)
    return parts["train"], parts["test"]


def _release() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _predict_validation(fit: EllipticFit, split: EllipticSplit) -> np.ndarray:
    """Probabilidad de ilícita de los nodos de validación, sobre el grafo de entrenamiento y validación."""
    train = split.train
    assert train.val_idx is not None
    x = torch.as_tensor((signed_log1p(train.x.numpy()) - fit.mean) / fit.std, dtype=torch.float32)
    fit.network.eval()
    with torch.no_grad():
        logits = fit.network(x.to(fit.device), train.edge_index.to(fit.device))
    rows = torch.as_tensor(train.val_idx, dtype=torch.long, device=fit.device)
    return torch.sigmoid(logits)[rows].cpu().numpy()


def _per_step(
    labels: np.ndarray, scores: np.ndarray, steps: np.ndarray, threshold: float
) -> dict[str, dict[str, Any]]:
    """AUC-PR y F1 de la clase ilícita en cada paso; ``null`` si el paso no tiene ilícitos (``illicit: 0``)."""
    result: dict[str, dict[str, Any]] = {}
    for step in np.unique(steps):
        mask = steps == step
        y_step, n, illicit = labels[mask], int(mask.sum()), int(labels[mask].sum())
        if illicit == 0 or illicit == n:
            result[str(int(step))] = {"auc_pr": None, "f1": None, "n": n, "illicit": illicit}
            continue
        metrics = compute_metrics(y_step, scores[mask], threshold, ["auc_pr", "f1"])
        result[str(int(step))] = {**metrics, "n": n, "illicit": illicit}
    return result


def run_model(
    label: str,
    seed: int,
    device: str = "cpu",
    root: Path = DEFAULT_ROOT,
    output: Path = DEFAULT_OUTPUT,
    data: EllipticData | None = None,
    model_params: dict[str, Any] | None = None,
    model_grid: Sequence[dict[str, Any]] | None = None,
) -> Path:
    """Corre el modelo ``label`` con la semilla ``seed`` y devuelve la ruta del JSON.

    ``data``, ``model_params`` y ``model_grid`` permiten pasar los datos o la configuración ya cargados
    (por defecto se leen de ``root`` y del YAML de ``MODEL_SPECS``).
    """
    spec = MODEL_SPECS[label]
    state = git_state()
    path = run_path(output, label, seed)
    if is_done(path, state["commit"]):
        return path
    config = ExperimentConfig.load(CONFIGS_DIR / spec.yaml)
    params = dict(config.model_params if model_params is None else model_params)
    grid = list(config.model_grid if model_grid is None else model_grid)
    if not grid:
        raise ValueError(f"{label}: la rejilla no tiene combinaciones.")

    started = datetime.now()
    use_cuda = device.startswith("cuda")
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
    data = load_elliptic(root) if data is None else data
    split = temporal_split(data)
    test_nodes = np.flatnonzero(data.time_step > TRAIN_LAST_STEP)
    steps = data.time_step[test_nodes[split.test.idx]]
    nodes = test_nodes[split.test.idx]
    labels = split.test.y[split.test.idx].astype(np.int64)

    tab: TabularSplit | None = None
    if spec.kind != "gnn":
        structural = _structural(split, seed, output) if spec.group == "G2" else None
        tab = build_tabular(data, split, structural)
        val_labels = tab.data.y[tab.val_idx]
    else:
        assert split.train.val_idx is not None
        val_labels = split.train.y[split.train.val_idx].astype(np.int64)

    val_auc_pr: list[float | None] = []
    oom_combos: list[int] = []
    best: tuple[Any, np.ndarray] | None = None
    selected = -1
    fit_seconds = 0.0
    for index, combo in enumerate(grid):
        fit_started = time.perf_counter()
        try:
            if tab is not None:
                combo_params = {**params, **combo}
                if spec.kind == "mlp":
                    combo_params["device"] = device
                model: Any = create_detector(config.model_name, seed=seed, **combo_params)
                model.fit(tab.data, tab.train_idx, tab.val_idx)
                fit_seconds += time.perf_counter() - fit_started
                val_scores = model.predict_proba(tab.data, tab.val_idx)
            else:
                merged = {**params, **combo}
                model = fit_gnn(
                    split,
                    seed,
                    conv=GNN_CONV[config.model_name],
                    hidden_channels=merged["hidden_channels"],
                    heads=merged.get("heads", 1),
                    num_layers=merged["num_layers"],
                    lr=merged["lr"],
                    dropout=merged["dropout"],
                    weight_decay=merged["weight_decay"],
                    epochs=merged["epochs"],
                    patience=merged["patience"],
                    device=device,
                )
                fit_seconds += time.perf_counter() - fit_started
                val_scores = _predict_validation(model, split)
        except OutOfMemory:
            fit_seconds += time.perf_counter() - fit_started
            val_auc_pr.append(None)
            oom_combos.append(index)
            _release()
            continue
        val_auc_pr.append(auc_pr(val_labels, val_scores))
        if best is None or val_auc_pr[index] > val_auc_pr[selected]:  # type: ignore[operator]
            best, selected = (model, val_scores), index
        del model, val_scores
        _release()
    if best is None:
        raise RuntimeError(f"{label}, semilla {seed}: todas las combinaciones agotaron la memoria.")

    model, val_scores = best
    threshold = create_threshold_policy("max_f1").select(val_labels, val_scores)
    scores = model.predict_proba(tab.data, tab.test_idx) if tab is not None else predict_test(model, split)
    scores = np.asarray(scores, dtype=np.float64)
    if tab is not None:
        np.testing.assert_array_equal(tab.data.y[tab.test_idx], labels)
    record: dict[str, Any] = {
        "label": label,
        "commit": state["commit"],
        "dirty": state["dirty"],
        "device": device,
        "seed": seed,
        "selected": selected,
        "params": dict(grid[selected]),
        "val_auc_pr": val_auc_pr,
        "oom_combos": oom_combos,
        "threshold": threshold,
        "global": compute_metrics(labels, scores, threshold, ["auc_pr", "f1"]),
        "per_step": _per_step(labels, scores, steps, threshold),
        "fit_seconds": round(fit_seconds, 3),
    }
    if use_cuda:
        record["gpu_peak_mib"] = round(torch.cuda.max_memory_allocated() / 2**20, 1)
    record["started_at"] = started.isoformat(timespec="seconds")
    record["finished_at"] = datetime.now().isoformat(timespec="seconds")

    path.parent.mkdir(parents=True, exist_ok=True)
    predictions = pd.DataFrame({"node": nodes, "time_step": steps, "score": scores, "label": labels})
    predictions.to_parquet(path.with_name(f"seed_{seed}_predictions.parquet"))
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)  # el JSON es la marca de corrida terminada
    return path


def main(argv: Sequence[str] | None = None) -> None:
    """``python -m efd.elliptic_experiment --model <etiqueta> --device cpu|cuda [--seeds ...]``."""
    parser = argparse.ArgumentParser(description="Corrida de un modelo sobre Elliptic.")
    parser.add_argument("--model", required=True, choices=sorted(MODEL_SPECS))
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    commit = git_state()["commit"]
    pending = [s for s in args.seeds if not is_done(run_path(args.output, args.model, s), commit)]
    for seed in args.seeds:
        if seed not in pending:
            print(f"{args.model} semilla {seed}: ya hecha, se salta.")
    data = load_elliptic(args.root) if pending else None
    for seed in pending:
        started = time.perf_counter()
        path = run_model(args.model, seed, args.device, args.root, args.output, data=data)
        print(f"{args.model} semilla {seed}: {path} ({time.perf_counter() - started:.1f} s)")


if __name__ == "__main__":
    main()
