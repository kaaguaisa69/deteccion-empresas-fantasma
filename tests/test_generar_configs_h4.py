"""Pruebas del generador de configuraciones de H4, con los YAML reales de ``configs/``."""

from __future__ import annotations

import importlib.util
import shutil
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "generar_configs_h4", REPO / "scripts" / "generar_configs_h4.py"
)
assert _spec is not None and _spec.loader is not None
h4 = importlib.util.module_from_spec(_spec)
sys.modules["generar_configs_h4"] = h4
_spec.loader.exec_module(h4)

GPU_KEYS = {"mlp_g1", "sage_g3", "gat_g3"}
H4_DIR = Path("configs") / "experiments" / "h4"


def _read(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("repo")
    shutil.copytree(
        REPO / "configs",
        target / "configs",
        ignore=shutil.ignore_patterns("h4", "generator_h4"),
    )
    h4.main(["--root", str(target)])
    return target


def test_generator_configs(root: Path) -> None:
    files = sorted((root / "configs" / "generator_h4").glob("*.yaml"))
    assert len(files) == 8
    assert "prev1_medio_s42" not in {f.stem for f in files}
    base = _read(REPO / "configs" / "generator.yaml")
    for file in files:
        config = _read(file)
        prevalence = config["population"]["prevalence"]
        level = config["camouflage"]["level"]
        assert file.stem == f"prev{prevalence * 100:g}_{level}_s{config['seed']}"
        assert prevalence in (0.005, 0.01, 0.02)
        assert level in ("bajo", "medio", "alto")
        assert config["output_root"] == "data/synthetic"
        config["population"]["prevalence"] = base["population"]["prevalence"]
        config["camouflage"]["level"] = base["camouflage"]["level"]
        assert config == base


def test_experiment_configs(root: Path) -> None:
    files = sorted((root / H4_DIR).glob("*.yaml"))
    assert len(files) == 70
    assert sum(f.name.startswith("h4rep_") for f in files) == 7
    for key, (original, index, gpu) in h4.MODELS.items():
        source = _read(REPO / "configs" / "experiments" / original)
        combo = source["model"]["grid"][index]
        for scenario, _, _ in h4.scenarios():
            config = _read(root / H4_DIR / f"h4_{scenario}_{key}.yaml")
            assert "grid" not in config["model"]
            assert config["experiment"]["name"] == f"h4_{scenario}_{key}"
            assert config["experiment"]["scenario"] == f"data/synthetic/{scenario}"
            expected = {**source["model"]["params"], **combo}
            if gpu:
                expected["device"] = "cuda"
            assert config["model"]["params"] == expected
            assert ("device" in config["model"]["params"]) == (key in GPU_KEYS)
            for section in ("splits", "threshold", "evaluation", "features"):
                assert config[section] == source[section]
            assert config["experiment"]["seeds"] == source["experiment"]["seeds"]
        rep = _read(root / H4_DIR / f"h4rep_prev1_medio_s42_{key}.yaml")
        assert rep["experiment"]["name"] == f"h4rep_prev1_medio_s42_{key}"
        assert rep["experiment"]["scenario"] == "data/synthetic/prev1_medio_s42"


def test_fixed_combinations() -> None:
    indices = {key: spec[1] for key, spec in h4.MODELS.items()}
    assert indices == {
        "rf_g1": 3,
        "xgb_g1": 0,
        "mlp_g1": 8,
        "rf_g2": 3,
        "xgb_g2": 1,
        "sage_g3": 7,
        "gat_g3": 0,
    }


def test_orden(root: Path) -> None:
    lines = (root / H4_DIR / "ORDEN.txt").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 8 + 70
    assert not any("generation" in line and "prev1_medio_s42" in line for line in lines)
    assert lines[0] == (
        ".venv/Scripts/python -m efd.generation --config configs/generator_h4/prev0.5_bajo_s42.yaml"
    )
    assert lines[1].startswith(".venv/Scripts/python -m efd.experiments")
    assert "h4_prev0.5_bajo_s42_rf_g1.yaml" in lines[1]
    assert lines[5].startswith(".venv-gpu/Scripts/python -m efd.experiments")
    assert "h4_prev0.5_bajo_s42_mlp_g1.yaml" in lines[5]
    assert "h4rep_prev1_medio_s42_gat_g3" in lines[-1]
    for line in lines:
        if "efd.experiments" in line:
            uses_gpu = any(f"_{key}.yaml" in line for key in GPU_KEYS)
            assert line.startswith(".venv-gpu") == uses_gpu
