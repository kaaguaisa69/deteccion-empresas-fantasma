"""Pruebas del análisis de H4 con corridas falsas en ``tmp_path``."""

import json

import numpy as np
import pandas as pd
import pytest

from efd.experiments.analysis_h4 import (
    BASE,
    LIMITATION,
    MODEL_KEYS,
    SCENARIOS,
    analyze_h4,
    load_h4,
    main,
    render,
)

LABELS = list(MODEL_KEYS)
KEYS = [(s, f) for s in (42, 43, 44) for f in range(5)]
BASES = {
    "RF G1": 0.40,
    "XGBoost G1": 0.50,
    "MLP G1": 0.30,
    "RF G2": 0.45,
    "XGBoost G2": 0.60,
    "GraphSAGE G3": 0.65,
    "GAT G3": 0.70,
}


def make_values(overrides=None, noise=0.02):
    """Escenario -> modelo -> 15 AUC-PR; ``overrides[(escenario, modelo)]`` reemplaza la columna."""
    rng = np.random.default_rng(0)
    values = {s: {m: BASES[m] + rng.uniform(-noise, noise, len(KEYS)) for m in LABELS} for s in SCENARIOS}
    for (s, m), column in (overrides or {}).items():
        values[s][m] = np.asarray(column, dtype=float)
    return values


def write_run(root, name, column, *, ids_suffix="", score_shift=None, stamp="20261127-100000"):
    folder = root / f"{stamp}_{name}"
    folder.mkdir(parents=True)
    folds = [
        {"seed": s, "fold": f, "subpopulations": {"sin_p1": {"metrics": {"auc_pr": float(column[i])}}}}
        for i, (s, f) in enumerate(KEYS)
    ]
    (folder / "metrics.json").write_text(json.dumps({"folds": folds}), encoding="utf-8")
    (folder / "run_info.json").write_text(json.dumps({"commit": "abc1234"}), encoding="utf-8")
    rows = [
        {"taxpayer_id": f"t{s}-{f}-{k}{ids_suffix}", "seed": s, "fold": f, "score": 0.1 * (k + 1), "label": 0}
        for s, f in KEYS
        for k in range(3)
    ]
    if score_shift:
        rows[score_shift[0]]["score"] += score_shift[1]
    pd.DataFrame(rows).to_parquet(folder / "predictions.parquet", index=False)


def write_all(root, values, *, rep_shift=None, skip=None, odd=None):
    """Escribe 63 corridas h4 y 7 h4rep. ``rep_shift[modelo]`` altera una puntuación de la repetición."""
    for s in SCENARIOS:
        for m in LABELS:
            if skip == (s, m):
                continue
            suffix = "x" if odd == (s, m) else ""
            write_run(root, f"h4_{s}_{MODEL_KEYS[m]}", values[s][m], ids_suffix=suffix)
    for m in LABELS:
        write_run(
            root,
            f"h4rep_{BASE}_{MODEL_KEYS[m]}",
            values[BASE][m],
            score_shift=(rep_shift or {}).get(m),
        )


def test_all_conditions_hold(tmp_path):
    write_all(tmp_path, make_values())
    result = analyze_h4(load_h4(tmp_path))
    assert result["a"]["holds"] and result["b"]["holds"] and result["c"]["holds"]
    assert result["h4"]["holds"] and result["h4"]["failed"] == []
    assert result["c"]["n_met"] == 9
    assert result["c"]["sign_probability"] == pytest.approx(1 / 512)
    report = render(result)
    assert "H4 se cumple" in report and LIMITATION in report


def test_a_detects_single_score_difference_and_names_model(tmp_path):
    write_all(tmp_path, make_values(), rep_shift={"GAT G3": (4, 1e-9)})
    result = analyze_h4(load_h4(tmp_path))
    assert result["a"]["differing"] == ["GAT G3"]
    assert result["a"]["models"]["GAT G3"]["n_scores_different"] == 1
    assert result["a"]["models"]["XGBoost G1"]["n_scores_different"] == 0
    assert not result["h4"]["holds"]
    assert result["h4"]["failed"] == ["(a) reproducibilidad del escenario base"]
    assert "GAT G3" in render(result)


def test_b_flags_model_and_scenario_and_ignores_half_percent(tmp_path):
    wide = np.tile([0.1, 0.9], 8)[:15]  # desviación ~0.4
    overrides = {
        ("prev2_alto_s42", "MLP G1"): wide,
        ("prev0.5_bajo_s42", "RF G1"): wide,
    }
    write_all(tmp_path, make_values(overrides))
    result = analyze_h4(load_h4(tmp_path))
    assert [(e["scenario"], e["model"]) for e in result["b"]["exceeding"]] == [("prev2_alto_s42", "MLP G1")]
    assert result["b"]["n_checked"] == 42
    assert not result["b"]["holds"]
    assert result["h4"]["failed"] == ["(b) estabilidad (desviación <= 0.05 en prevalencia 1 % y 2 %)"]


def test_b_ignores_half_percent_alone(tmp_path):
    wide = np.tile([0.1, 0.9], 8)[:15]
    write_all(tmp_path, make_values({("prev0.5_medio_s42", "GAT G3"): wide}))
    result = analyze_h4(load_h4(tmp_path))
    assert result["b"]["holds"] and result["b"]["exceeding"] == []


def _lose(scenarios, model):
    return {(s, model): np.full(15, 0.2) for s in scenarios}


def test_c_eight_of_nine_holds_and_seven_does_not(tmp_path):
    ok = tmp_path / "ok"
    write_all(ok, make_values(_lose(SCENARIOS[:1], "GAT G3")))
    result = analyze_h4(load_h4(ok))
    assert result["c"]["n_met"] == 8 and result["c"]["holds"]
    assert result["c"]["sign_probability"] == pytest.approx(10 / 512)
    assert result["h4"]["holds"]

    bad = tmp_path / "bad"
    overrides = _lose(SCENARIOS[:1], "GAT G3") | _lose(SCENARIOS[1:2], "XGBoost G2")
    write_all(bad, make_values(overrides))
    result = analyze_h4(load_h4(bad))
    assert result["c"]["n_met"] == 7 and not result["c"]["holds"]
    assert not result["h4"]["holds"]
    assert result["h4"]["failed"] == ["(c) consistencia (al menos 8 de 9 escenarios)"]
    assert "H4 no se cumple" in render(result)


def test_h4_names_every_failed_condition(tmp_path):
    wide = np.tile([0.1, 0.9], 8)[:15]
    overrides = _lose(SCENARIOS[:2], "GAT G3") | {("prev2_alto_s42", "RF G2"): wide}
    write_all(tmp_path, make_values(overrides), rep_shift={"RF G1": (0, 0.5)})
    result = analyze_h4(load_h4(tmp_path))
    assert len(result["h4"]["failed"]) == 3
    assert not result["h4"]["holds"]


def test_complementary_uses_holm_with_nine(tmp_path):
    write_all(tmp_path, make_values())
    result = analyze_h4(load_h4(tmp_path))
    comp = result["complementary"]
    assert list(comp) == SCENARIOS
    p = [comp[s]["p_value"] for s in SCENARIOS]
    smallest = min(p)
    adjusted = [comp[s]["p_adjusted"] for s in SCENARIOS]
    assert min(adjusted) == pytest.approx(min(1.0, 9 * smallest))
    assert all(c["reduction"] > 0 for c in comp.values())


def test_error_when_partitions_differ(tmp_path):
    write_all(tmp_path, make_values(), odd=("prev1_bajo_s42", "MLP G1"))
    with pytest.raises(ValueError, match="difieren"):
        load_h4(tmp_path)


def test_error_when_run_missing(tmp_path):
    write_all(tmp_path, make_values(), skip=("prev2_medio_s42", "GAT G3"))
    with pytest.raises(FileNotFoundError):
        load_h4(tmp_path)


def test_main_writes_outputs(tmp_path, capsys):
    runs, out = tmp_path / "runs", tmp_path / "out"
    runs.mkdir()
    write_all(runs, make_values())
    assert main(["--runs-root", str(runs), "--output", str(out)]) == 0
    assert (out / "analisis_h4.md").exists()
    payload = json.loads((out / "analisis_h4.json").read_text(encoding="utf-8"))
    assert payload["h4"]["holds"] is True
    assert "H4" in capsys.readouterr().out
