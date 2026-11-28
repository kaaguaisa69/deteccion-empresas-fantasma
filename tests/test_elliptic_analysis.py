"""Pruebas del análisis por paso en Elliptic con corridas falsas en ``tmp_path``."""

import json

import numpy as np
import pytest

from efd.elliptic_analysis import LIMITATION, analyze_elliptic, load_per_step, main, render
from efd.elliptic_experiment import run_path
from efd.experiments.analysis import MODELS

LABELS = list(MODELS)
SEEDS = (42, 43, 44)
STEPS = range(35, 50)
BASES = {
    "RF G1": 0.60,
    "XGBoost G1": 0.50,
    "MLP G1": 0.30,
    "RF G2": 0.55,
    "XGBoost G2": 0.58,
    "GraphSAGE G3": 0.70,
    "GAT G3": 0.65,
}


def write_all(output, bases=BASES, empty_step=None, commit="abc1234", skip=None):
    rng = np.random.default_rng(0)
    for label in LABELS:
        for seed in SEEDS:
            if skip == (label, seed):
                continue
            per_step = {}
            for step in STEPS:
                if step == empty_step:
                    per_step[str(step)] = {"auc_pr": None, "f1": None, "n": 10, "illicit": 0}
                else:
                    value = bases[label] + 0.001 * (step - 35) + rng.uniform(-0.01, 0.01)
                    per_step[str(step)] = {"auc_pr": float(value), "f1": 0.4, "n": 10, "illicit": 3}
            record = {
                "commit": commit,
                "seed": seed,
                "selected": 1,
                "params": {"a": 1},
                "oom_combos": [],
                "global": {"auc_pr": bases[label], "f1": 0.4},
                "per_step": per_step,
                "fit_seconds": 1.5,
                "started_at": "2026-11-27T10:00:00",
                "finished_at": "2026-11-27T10:01:00",
            }
            path = run_path(output, label, seed)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(record), encoding="utf-8")


def test_matrix_averages_seeds_and_excludes_empty_step(tmp_path):
    write_all(tmp_path, empty_step=40)
    matrix, labels, runs = load_per_step(tmp_path)
    assert labels == LABELS
    assert matrix.shape == (14, 7)
    assert 40 not in runs["RF G1"]["valid_steps"]
    assert runs["RF G1"]["excluded_steps"] == [40]
    expected = np.mean([runs["RF G1"]["records"][s]["per_step"]["35"]["auc_pr"] for s in SEEDS])
    assert matrix[0, 0] == pytest.approx(expected)
    result = analyze_elliptic(matrix, labels, runs)
    assert result["excluded_steps"] == [40] and result["n_steps"] == 14
    assert "Pasos excluidos por no tener ilícitos: 1 (40)" in render(result)


def test_best_g1_can_be_rf_and_report_has_required_parts(tmp_path):
    write_all(tmp_path)
    matrix, labels, runs = load_per_step(tmp_path)
    result = analyze_elliptic(matrix, labels, runs)
    assert result["best"]["G1"] == "RF G1"
    assert "h1" not in result
    report = render(result)
    for text in (
        "## Friedman",
        "p ajustado (Holm)",
        "## ¿Se mantiene la conclusión del escenario sintético?",
        "F1 global (descriptivo)",
        "Pasos 35–42",
        "Pasos 43–49",
        LIMITATION,
    ):
        assert text in report
    assert result["maintains"]["holds"] is False  # el mejor G2 (0.58) no supera al mejor G1 (0.60)
    assert "no se mantiene" in report


def test_maintains_when_g2_and_g3_beat_g1(tmp_path):
    write_all(tmp_path, bases={**BASES, "RF G1": 0.40})
    matrix, labels, runs = load_per_step(tmp_path)
    result = analyze_elliptic(matrix, labels, runs)
    assert result["maintains"]["holds"] is True
    assert "sintético se mantiene" in render(result)


def test_stops_if_run_is_missing(tmp_path):
    write_all(tmp_path, skip=("GAT G3", 44))
    with pytest.raises(FileNotFoundError, match="GAT G3"):
        load_per_step(tmp_path)


def test_stops_if_valid_steps_differ(tmp_path):
    write_all(tmp_path)
    path = run_path(tmp_path, "GAT G3", 42)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["per_step"]["40"] = {"auc_pr": None, "f1": None, "n": 10, "illicit": 0}
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="difieren"):
        load_per_step(tmp_path)


def test_reports_differing_commits(tmp_path):
    write_all(tmp_path)
    path = run_path(tmp_path, "GAT G3", 42)
    record = json.loads(path.read_text(encoding="utf-8"))
    record["commit"] = "zzz9999"
    path.write_text(json.dumps(record), encoding="utf-8")
    result = analyze_elliptic(*load_per_step(tmp_path))
    assert result["commits_differ"]
    assert "commits distintos" in render(result)


def test_main_writes_markdown_and_json(tmp_path):
    write_all(tmp_path)
    assert main(["--output", str(tmp_path)]) == 0
    assert (tmp_path / "analisis_elliptic.md").exists()
    data = json.loads((tmp_path / "analisis_elliptic.json").read_text(encoding="utf-8"))
    assert data["n_steps"] == 15
