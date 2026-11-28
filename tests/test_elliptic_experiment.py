"""Pruebas de la corrida por modelo y semilla sobre un Elliptic sintético (sin leer data/ ni results/)."""

import json

import numpy as np
import pandas as pd
import pytest
import torch

import efd.elliptic_experiment as experiment
from efd.elliptic import EllipticData
from efd.elliptic_experiment import MODEL_SPECS, run_model, run_path

RF_PARAMS = {"n_estimators": 10}
RF_GRID = [{"min_samples_leaf": 1}, {"min_samples_leaf": 5}]
GAT_PARAMS = {"num_layers": 1, "lr": 0.01, "weight_decay": 0.0005, "epochs": 30, "patience": 5}
GAT_GRID = [
    {"heads": 2, "hidden_channels": 4, "dropout": 0.3},
    {"heads": 2, "hidden_channels": 8, "dropout": 0.3},
]
TOP_KEYS = {
    "commit",
    "device",
    "seed",
    "selected",
    "params",
    "val_auc_pr",
    "threshold",
    "global",
    "per_step",
    "fit_seconds",
    "started_at",
    "finished_at",
}


def synthetic(no_illicit_step: int | None = None) -> EllipticData:
    rng = np.random.default_rng(0)
    per_step, steps = 30, 49
    n = per_step * steps
    time_step = np.repeat(np.arange(1, steps + 1), per_step)
    y = rng.choice([0, 1, 2], size=n, p=[0.6, 0.25, 0.15])
    if no_illicit_step is not None:
        y[(time_step == no_illicit_step) & (y == 1)] = 0
    x = rng.normal(size=(n, 6))
    x[:, 0] += (y == 1) * 3.0
    edges = []
    for s in range(steps):
        nodes = np.arange(s * per_step, (s + 1) * per_step)
        src = rng.choice(nodes, 40)
        dst = nodes[(src - nodes[0] + rng.integers(1, per_step, 40)) % per_step]  # sin lazos propios
        edges += [src, dst]
    edge_index = np.stack([np.concatenate(edges[0::2]), np.concatenate(edges[1::2])])
    return EllipticData(torch.tensor(x, dtype=torch.float32), torch.tensor(edge_index), y, time_step)


@pytest.fixture(autouse=True)
def fixed_commit(monkeypatch):
    monkeypatch.setattr(experiment, "git_state", lambda: {"commit": "abc123", "dirty": False})


def _run(label, tmp_path, data=None, seed=1, **kwargs):
    gnn = MODEL_SPECS[label].kind == "gnn"
    return run_model(
        label,
        seed,
        "cpu",
        output=tmp_path,
        data=synthetic() if data is None else data,
        model_params=GAT_PARAMS if gnn else RF_PARAMS,
        model_grid=GAT_GRID if gnn else RF_GRID,
        **kwargs,
    )


def test_rf_g1_writes_json_and_predictions(tmp_path):
    path = _run("RF G1", tmp_path)
    assert path == run_path(tmp_path, "RF G1", 1)
    record = json.loads(path.read_text(encoding="utf-8"))
    assert TOP_KEYS <= record.keys()
    assert "gpu_peak_mib" not in record
    assert record["commit"] == "abc123" and record["device"] == "cpu" and record["seed"] == 1
    assert record["selected"] in (0, 1) and len(record["val_auc_pr"]) == 2
    assert set(record["global"]) == {"auc_pr", "f1"}
    assert record["global"]["auc_pr"] > 0.8
    assert sorted(map(int, record["per_step"])) == list(range(35, 50))
    assert set(record["per_step"]["40"]) == {"auc_pr", "f1", "n", "illicit"}
    predictions = pd.read_parquet(path.with_name("seed_1_predictions.parquet"))
    assert list(predictions.columns) == ["node", "time_step", "score", "label"]
    assert predictions["time_step"].min() == 35 and set(predictions["label"]) == {0, 1}


def test_gat_writes_json(tmp_path):
    record = json.loads(_run("GAT G3", tmp_path).read_text(encoding="utf-8"))
    assert TOP_KEYS <= record.keys()
    assert record["params"] == GAT_GRID[record["selected"]]
    assert record["global"]["auc_pr"] > 0.6


def test_rf_g2_uses_structural_cache(tmp_path):
    data = synthetic()
    _run("RF G2", tmp_path, data=data)
    cache = tmp_path / "features" / "seed_1.parquet"
    assert cache.exists()
    table = pd.read_parquet(cache)
    assert set(table["part"]) == {"train", "test"}
    mtime = cache.stat().st_mtime_ns
    run_path(tmp_path, "RF G2", 1).unlink()
    _run("RF G2", tmp_path, data=data)
    assert cache.stat().st_mtime_ns == mtime


def test_step_without_illicit_is_null_and_does_not_stop(tmp_path):
    record = json.loads(
        _run("RF G1", tmp_path, data=synthetic(no_illicit_step=40)).read_text(encoding="utf-8")
    )
    entry = record["per_step"]["40"]
    assert entry["illicit"] == 0 and entry["auc_pr"] is None and entry["f1"] is None and entry["n"] > 0
    assert record["per_step"]["41"]["auc_pr"] is not None


def test_skips_done_seed_and_rejects_other_commit(tmp_path, monkeypatch):
    path = _run("RF G1", tmp_path)
    before = path.stat().st_mtime_ns
    assert _run("RF G1", tmp_path) == path
    assert path.stat().st_mtime_ns == before
    monkeypatch.setattr(experiment, "git_state", lambda: {"commit": "other", "dirty": False})
    with pytest.raises(RuntimeError, match="commit"):
        _run("RF G1", tmp_path)


def test_oom_combo_is_not_selected(tmp_path, monkeypatch):
    real = experiment.fit_gnn
    calls = {"n": 0}

    def flaky(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:  # la combinación 0 sería la elegida en un empate o si fuera mejor
            raise torch.OutOfMemoryError("simulado")
        return real(*args, **kwargs)

    monkeypatch.setattr(experiment, "fit_gnn", flaky)
    record = json.loads(_run("GAT G3", tmp_path).read_text(encoding="utf-8"))
    assert record["val_auc_pr"][0] is None and record["oom_combos"] == [0]
    assert record["selected"] == 1 and record["val_auc_pr"][1] is not None


def test_all_oom_stops(tmp_path, monkeypatch):
    def always(*args, **kwargs):
        raise torch.OutOfMemoryError("simulado")

    monkeypatch.setattr(experiment, "fit_gnn", always)
    with pytest.raises(RuntimeError, match="memoria"):
        _run("GAT G3", tmp_path)
    assert not run_path(tmp_path, "GAT G3", 1).exists()
