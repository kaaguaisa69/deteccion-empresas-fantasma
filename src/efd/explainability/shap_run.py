"""SHAP sobre XGBoost G1 y G2 en el escenario base, con la combinación fija de hiperparámetros.

Orden: ``python -m efd.explainability.shap_run [--scenario data/synthetic/prev1_medio_s42] [--output results/h3]``.
Escribe ``shap_g1.json`` y ``shap_g2.json`` con el ranking de media |SHAP| por variable y, en G2, la suma
por grupo (estructurales frente a transaccionales). Es descriptivo y no entra en el criterio de H3.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efd.evaluation.splits import stratified_folds
from efd.experiments.assembly import assemble_experiment_data, load_scenario
from efd.experiments.config import ExperimentConfig
from efd.explainability.shap_explainer import ShapExplainer
from efd.graph.structural import STRUCTURAL_COLUMNS
from efd.models import create_detector

CONFIGS_DIR = Path(__file__).resolve().parents[3] / "configs" / "experiments"
DEFAULT_SCENARIO = Path("data/synthetic/prev1_medio_s42")
DEFAULT_OUTPUT = Path("results/h3")
SEED = 42
FOLD = 0
MAX_ROWS = 2000
# Grupo -> (YAML, índice de la combinación fija de la rejilla).
GROUPS: dict[str, tuple[str, int]] = {
    "g1": ("xgb_g1_v2_ajuste.yaml", 0),
    "g2": ("xgb_g2_v2_ajuste.yaml", 1),
}


def summarize_attributions(
    attributions: pd.DataFrame, group_columns: dict[str, Sequence[str]] | None = None
) -> dict[str, Any]:
    """Ranking de media del valor absoluto por variable y, si se piden, suma por grupo."""
    mean_abs = attributions.abs().mean().sort_values(ascending=False)
    summary: dict[str, Any] = {
        "ranking": [{"feature": name, "mean_abs_shap": float(value)} for name, value in mean_abs.items()],
    }
    if group_columns is not None:
        summary["group_sums"] = {
            group: float(mean_abs[[c for c in columns if c in mean_abs.index]].sum())
            for group, columns in group_columns.items()
        }
    return summary


def run_group(key: str, scenario_path: Path, max_rows: int = MAX_ROWS) -> dict[str, Any]:
    """Entrena el XGBoost del grupo ``key`` y resume sus valores SHAP sobre filas de prueba."""
    yaml_name, combo_index = GROUPS[key]
    config = ExperimentConfig.load(CONFIGS_DIR / yaml_name)
    params = {**config.model_params, **config.model_grid[combo_index]}
    scenario = load_scenario(scenario_path)
    assembled = assemble_experiment_data(scenario, config.feature_set, config.feature_params, SEED, False)
    data = assembled.data
    fold = stratified_folds(data.y, config.n_splits, config.val_size, SEED)[FOLD]
    detector = create_detector(config.model_name, seed=SEED, **params)
    detector.fit(data, fold.train_idx, fold.val_idx)

    test_idx = fold.test_idx
    if test_idx.size > max_rows:
        rng = np.random.default_rng(SEED)
        test_idx = np.sort(rng.choice(test_idx, size=max_rows, replace=False))
    explanation = ShapExplainer(seed=SEED).explain(detector, data, test_idx)

    group_columns = None
    if key == "g2":
        columns = list(data.features.columns)
        group_columns = {
            "transaccionales": [c for c in columns if c not in STRUCTURAL_COLUMNS],
            "estructurales": [c for c in columns if c in STRUCTURAL_COLUMNS],
        }
    result = summarize_attributions(explanation.feature_attributions, group_columns)
    return {
        "group": key.upper(),
        "scenario": str(scenario_path),
        "seed": SEED,
        "fold": FOLD,
        "model_params": params,
        "n_rows": int(test_idx.size),
        **result,
    }


def run_shap(
    output: Path = DEFAULT_OUTPUT, scenario: Path = DEFAULT_SCENARIO, max_rows: int = MAX_ROWS
) -> list[Path]:
    """Calcula y guarda ``shap_g1.json`` y ``shap_g2.json`` en ``output``."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    written = []
    for key in GROUPS:
        path = output / f"shap_{key}.json"
        result = run_group(key, Path(scenario), max_rows)
        path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        written.append(path)
    return written


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="SHAP para XGBoost G1 y G2 (descriptivo).")
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    for path in run_shap(args.output, args.scenario):
        print(f"Escrito {path}")


if __name__ == "__main__":
    main()
