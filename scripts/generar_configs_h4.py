"""Genera las configuraciones de la sensibilidad H4 (9 escenarios, 7 modelos con combinación fija).

Escribe, bajo la raíz del repositorio:

- ``configs/generator_h4/<escenario>.yaml``: 8 YAML del generador (el base no se genera).
- ``configs/experiments/h4/<escenario>_<clave>.yaml``: un YAML por escenario y modelo, sin ``grid``.
- ``configs/experiments/h4/h4rep_prev1_medio_s42_<clave>.yaml``: repetición del escenario base.
- ``configs/experiments/h4/ORDEN.txt``: las órdenes en el orden de ejecución.

Uso: ``python scripts/generar_configs_h4.py [--root RAÍZ]``.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
from typing import Any

import yaml

SEED = 42
BASE_SCENARIO = "prev1_medio_s42"
PREVALENCES = (0.005, 0.01, 0.02)
LEVELS = ("bajo", "medio", "alto")

# clave -> (YAML original, posición de la combinación en el grid, ¿usa GPU?)
MODELS: dict[str, tuple[str, int, bool]] = {
    "rf_g1": ("rf_g1_v2_ajuste.yaml", 3, False),
    "xgb_g1": ("xgb_g1_v2_ajuste.yaml", 0, False),
    "mlp_g1": ("mlp_g1_v2_ajuste.yaml", 8, True),
    "rf_g2": ("rf_g2_v2_ajuste.yaml", 3, False),
    "xgb_g2": ("xgb_g2_v2_ajuste.yaml", 1, False),
    "sage_g3": ("sage_g3_v2_ajuste.yaml", 7, True),
    "gat_g3": ("gat_g3_v2_ajuste.yaml", 0, True),
}

PYTHON_CPU = ".venv/Scripts/python"
PYTHON_GPU = ".venv-gpu/Scripts/python"


def scenario_name(prevalence: float, level: str, seed: int = SEED) -> str:
    """Mismo formato que ``GeneratorConfig.scenario_name``."""
    return f"prev{prevalence * 100:g}_{level}_s{seed}"


def scenarios() -> list[tuple[str, float, str]]:
    """Los 9 escenarios como (nombre, prevalencia, nivel de camuflaje)."""
    return [(scenario_name(p, lv), p, lv) for p in PREVALENCES for lv in LEVELS]


def _load(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def _dump(data: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)


def generator_config(base: dict[str, Any], prevalence: float, level: str) -> dict[str, Any]:
    """Copia del generador base cambiando solo la prevalencia y el nivel de camuflaje."""
    config = copy.deepcopy(base)
    config["population"]["prevalence"] = prevalence
    config["camouflage"]["level"] = level
    return config


def experiment_config(
    base: dict[str, Any], run_name: str, scenario: str, index: int, gpu: bool
) -> dict[str, Any]:
    """Experimento sin ``grid``: ``model.params`` más la combinación fijada."""
    config = copy.deepcopy(base)
    grid = config["model"].pop("grid")
    config["model"]["params"] = {**config["model"].get("params", {}), **grid[index]}
    if gpu:
        config["model"]["params"]["device"] = "cuda"
    config["experiment"]["name"] = run_name
    config["experiment"]["scenario"] = f"data/synthetic/{scenario}"
    return config


def generate(root: Path) -> list[str]:
    """Escribe todos los YAML y ``ORDEN.txt``; devuelve las órdenes."""
    configs = root / "configs"
    base_generator = _load(configs / "generator.yaml")
    originals = {key: _load(configs / "experiments" / spec[0]) for key, spec in MODELS.items()}
    # CPU primero y redes después, dentro de cada escenario.
    ordered_keys = sorted(MODELS, key=lambda key: MODELS[key][2])
    commands: list[str] = []

    def write_runs(prefix: str, scenario: str) -> None:
        for key in ordered_keys:
            _, index, gpu = MODELS[key]
            run_name = f"{prefix}_{key}"
            relative = f"configs/experiments/h4/{run_name}.yaml"
            _dump(
                experiment_config(originals[key], run_name, scenario, index, gpu),
                root / relative,
            )
            python = PYTHON_GPU if gpu else PYTHON_CPU
            commands.append(f"{python} -m efd.experiments --config {relative}")

    for name, prevalence, level in scenarios():
        if name != BASE_SCENARIO:
            relative = f"configs/generator_h4/{name}.yaml"
            _dump(generator_config(base_generator, prevalence, level), root / relative)
            commands.append(f"{PYTHON_CPU} -m efd.generation --config {relative}")
        write_runs(f"h4_{name}", name)
    write_runs(f"h4rep_{BASE_SCENARIO}", BASE_SCENARIO)

    order = root / "configs" / "experiments" / "h4" / "ORDEN.txt"
    order.parent.mkdir(parents=True, exist_ok=True)
    order.write_text("\n".join(commands) + "\n", encoding="utf-8")
    return commands


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[1],
        help="raíz del repositorio (por defecto, donde está este script)",
    )
    args = parser.parse_args(argv)
    for command in generate(args.root):
        print(command)


if __name__ == "__main__":
    main()
