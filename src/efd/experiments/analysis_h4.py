"""Análisis de H4: sensibilidad de los siete modelos en nueve escenarios sintéticos.

Condiciones: (a) reproducibilidad del escenario base, (b) estabilidad (desviación <= 0,05 en prevalencia 1 % y
2 %), (c) consistencia (XGBoost G2 y GAT G3 superan a XGBoost G1 en al menos 8 de 9 escenarios).

Orden: ``python -m efd.experiments.analysis_h4 [--runs-root results/runs] [--output results/analisis]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from math import comb
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from efd.evaluation.significance import error_reduction, holm_adjust, paired_wilcoxon
from efd.experiments.analysis import _commit_of, _latest_run, _partitions

PREVALENCES = ("0.5", "1", "2")
LEVELS = ("bajo", "medio", "alto")
SCENARIOS: list[str] = [f"prev{p}_{n}_s42" for p in PREVALENCES for n in LEVELS]
BASE = "prev1_medio_s42"
MODEL_KEYS: dict[str, str] = {
    "RF G1": "rf_g1",
    "XGBoost G1": "xgb_g1",
    "MLP G1": "mlp_g1",
    "RF G2": "rf_g2",
    "XGBoost G2": "xgb_g2",
    "GraphSAGE G3": "sage_g3",
    "GAT G3": "gat_g3",
}
BASELINE = "XGBoost G1"
CHALLENGERS = ("XGBoost G2", "GAT G3")
STD_LIMIT = 0.05
MIN_SCENARIOS = 8
LIMITATION = "Los escenarios comparten generador y no son independientes; la prueba de signos es orientativa."
CONDITION_NAMES = {
    "a": "(a) reproducibilidad del escenario base",
    "b": "(b) estabilidad (desviación <= 0.05 en prevalencia 1 % y 2 %)",
    "c": "(c) consistencia (al menos 8 de 9 escenarios)",
}
DEFAULT_RUNS_ROOT = Path("results/runs")
DEFAULT_OUTPUT = Path("results/analisis")


def _is_gated(scenario: str) -> bool:
    """Los escenarios de prevalencia 0,5 % se reportan sin umbral."""
    return not scenario.startswith("prev0.5_")


def _auc_column(directory: Path) -> tuple[list[tuple[int, int]], list[float]]:
    metrics = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    folds = sorted(metrics["folds"], key=lambda f: (f["seed"], f["fold"]))
    keys = [(int(f["seed"]), int(f["fold"])) for f in folds]
    return keys, [float(f["subpopulations"]["sin_p1"]["metrics"]["auc_pr"]) for f in folds]


def _sorted_scores(directory: Path) -> pd.DataFrame:
    frame = pd.read_parquet(
        directory / "predictions.parquet", columns=["taxpayer_id", "seed", "fold", "score"]
    )
    return frame.sort_values(["seed", "fold", "taxpayer_id"]).reset_index(drop=True)


def _load_group(runs_root: Path, prefix: str) -> tuple[dict[str, Path], dict[str, np.ndarray]]:
    """Carga las siete corridas ``<prefix>_<clave>`` y verifica que compartan particiones."""
    directories: dict[str, Path] = {}
    columns: dict[str, np.ndarray] = {}
    reference: tuple[list[tuple[int, int]], dict] | None = None
    first = next(iter(MODEL_KEYS))
    for label, key in MODEL_KEYS.items():
        directory = _latest_run(runs_root, f"{prefix}_{key}")
        keys, values = _auc_column(directory)
        partitions = _partitions(directory)
        if reference is None:
            reference = (keys, partitions)
        elif keys != reference[0] or partitions != reference[1]:
            raise ValueError(
                f"Las particiones de {label} difieren de las de {first} en {prefix}; no hay parejas válidas."
            )
        directories[label] = directory
        columns[label] = np.asarray(values, dtype=float)
    return directories, columns


def load_h4(runs_root: Path) -> dict[str, Any]:
    """Lee las 63 corridas ``h4_…`` y las 7 ``h4rep_…`` del escenario base.

    Devuelve ``scenarios`` (escenario -> modelo -> AUC-PR sin P1 de las 15 mediciones), ``repeat`` (igual, de la
    repetición del base), ``reproducibility`` (por modelo, diferencias de AUC-PR y de puntuaciones entre las dos
    corridas del base) y ``runs`` (carpeta y commit de cada corrida).

    Raises:
        FileNotFoundError: si falta alguna corrida.
        ValueError: si las siete corridas de un escenario no comparten particiones, o la repetición no coincide
            con el base.
    """
    runs_root = Path(runs_root)
    scenarios: dict[str, dict[str, np.ndarray]] = {}
    runs: dict[str, dict[str, dict[str, Any]]] = {}
    base_dirs: dict[str, Path] = {}
    for scenario in SCENARIOS:
        directories, columns = _load_group(runs_root, f"h4_{scenario}")
        scenarios[scenario] = columns
        runs[scenario] = {m: {"folder": d.name, "commit": _commit_of(d)} for m, d in directories.items()}
        if scenario == BASE:
            base_dirs = directories
    rep_dirs, repeat = _load_group(runs_root, f"h4rep_{BASE}")
    runs[f"{BASE} (repetición)"] = {
        m: {"folder": d.name, "commit": _commit_of(d)} for m, d in rep_dirs.items()
    }

    reproducibility: dict[str, dict[str, Any]] = {}
    for label in MODEL_KEYS:
        if _partitions(base_dirs[label]) != _partitions(rep_dirs[label]):
            raise ValueError(f"Las particiones de {label} difieren entre el base y su repetición.")
        first, second = _sorted_scores(base_dirs[label]), _sorted_scores(rep_dirs[label])
        score_diff = np.abs(first["score"].to_numpy(dtype=float) - second["score"].to_numpy(dtype=float))
        auc_diff = np.abs(scenarios[BASE][label] - repeat[label])
        reproducibility[label] = {
            "n_scores_different": int((score_diff != 0).sum()),
            "max_score_difference": float(score_diff.max()) if score_diff.size else 0.0,
            "n_auc_different": int((auc_diff != 0).sum()),
            "max_auc_difference": float(auc_diff.max()),
        }
    return {"scenarios": scenarios, "repeat": repeat, "reproducibility": reproducibility, "runs": runs}


def sign_probability(k: int, n: int = 9) -> float:
    """P(X >= k) con X ~ Binomial(n, 0.5)."""
    return sum(comb(n, j) for j in range(k, n + 1)) / 2**n


def analyze_h4(data: dict[str, Any]) -> dict[str, Any]:
    """Evalúa las tres condiciones de H4 y el complementario GAT G3 contra XGBoost G1."""
    scenarios = data["scenarios"]
    table = {
        scenario: {
            label: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for label, v in columns.items()
        }
        for scenario, columns in scenarios.items()
    }

    repro = data["reproducibility"]
    differing = [m for m, r in repro.items() if r["n_scores_different"] or r["n_auc_different"]]
    cond_a = {
        "models": repro,
        "differing": differing,
        "max_score_difference": max(r["max_score_difference"] for r in repro.values()),
        "max_auc_difference": max(r["max_auc_difference"] for r in repro.values()),
        "holds": not differing,
    }

    exceeding = [
        {"scenario": s, "model": m, "std": table[s][m]["std"]}
        for s in SCENARIOS
        if _is_gated(s)
        for m in MODEL_KEYS
        if table[s][m]["std"] > STD_LIMIT
    ]
    cond_b = {
        "limit": STD_LIMIT,
        "exceeding": exceeding,
        "n_checked": sum(1 for s in SCENARIOS if _is_gated(s)) * len(MODEL_KEYS),
        "holds": not exceeding,
    }

    per_scenario = {}
    for s in SCENARIOS:
        base, g2, gat = (table[s][m]["mean"] for m in (BASELINE, *CHALLENGERS))
        per_scenario[s] = {
            "mean_xgb_g1": base,
            "mean_xgb_g2": g2,
            "mean_gat_g3": gat,
            "both_exceed": bool(g2 > base and gat > base),
        }
    n_met = sum(v["both_exceed"] for v in per_scenario.values())
    cond_c = {
        "scenarios": per_scenario,
        "n_met": n_met,
        "n_total": len(SCENARIOS),
        "minimum": MIN_SCENARIOS,
        "sign_probability": sign_probability(n_met, len(SCENARIOS)),
        "holds": n_met >= MIN_SCENARIOS,
    }

    tests = [paired_wilcoxon(scenarios[s]["GAT G3"], scenarios[s][BASELINE]) for s in SCENARIOS]
    adjusted = holm_adjust([t["p_value"] for t in tests])
    complementary = {
        s: {
            "reduction": error_reduction(table[s][BASELINE]["mean"], table[s]["GAT G3"]["mean"]),
            "statistic": t["statistic"],
            "p_value": t["p_value"],
            "p_adjusted": p_adj,
        }
        for s, t, p_adj in zip(SCENARIOS, tests, adjusted, strict=True)
    }

    conditions = {"a": cond_a["holds"], "b": cond_b["holds"], "c": cond_c["holds"]}
    return {
        "table": table,
        "a": cond_a,
        "b": cond_b,
        "c": cond_c,
        "complementary": complementary,
        "h4": {
            "conditions": conditions,
            "failed": [CONDITION_NAMES[k] for k, ok in conditions.items() if not ok],
            "holds": all(conditions.values()),
        },
        "runs": data.get("runs", {}),
    }


def render(result: dict[str, Any]) -> str:
    """Genera el informe en Markdown."""
    labels = list(MODEL_KEYS)
    lines = [
        "# Análisis de H4 (sensibilidad)",
        "",
        "Métrica: AUC-PR sin P1, 15 mediciones por modelo y escenario (3 semillas × 5 particiones).",
        "",
        "## Media ± desviación por escenario y modelo",
        "",
        "| Escenario | " + " | ".join(labels) + " |",
        "| --- |" + " --- |" * len(labels),
    ]
    for s in SCENARIOS:
        cells = " | ".join(
            f"{result['table'][s][m]['mean']:.4f} ± {result['table'][s][m]['std']:.4f}" for m in labels
        )
        lines.append(f"| {s} | {cells} |")

    a, b, c = result["a"], result["b"], result["c"]
    lines += [
        "",
        f"## Condición (a): reproducibilidad del escenario base ({BASE})",
        "",
        "| Modelo | Puntuaciones distintas | Diferencia máxima de puntuación | Mediciones AUC-PR distintas "
        "| Diferencia máxima de AUC-PR |",
        "| --- | --- | --- | --- | --- |",
    ]
    for m in labels:
        r = a["models"][m]
        lines.append(
            f"| {m} | {r['n_scores_different']} | {r['max_score_difference']:.3g} | "
            f"{r['n_auc_different']} | {r['max_auc_difference']:.3g} |"
        )
    lines += [
        "",
        "Modelos que difieren: "
        + (", ".join(a["differing"]) if a["differing"] else "ninguno")
        + f". Diferencia máxima de puntuación: {a['max_score_difference']:.3g}.",
        f"Resultado: {'se cumple' if a['holds'] else 'no se cumple'}.",
        "",
        f"## Condición (b): estabilidad (desviación <= {STD_LIMIT}, prevalencia 1 % y 2 %)",
        "",
        "| Escenario | " + " | ".join(labels) + " |",
        "| --- |" + " --- |" * len(labels),
    ]
    for s in SCENARIOS:
        tag = "" if _is_gated(s) else " (sin umbral)"
        cells = []
        for m in labels:
            std = result["table"][s][m]["std"]
            cells.append(f"{std:.4f}" + (" **>**" if _is_gated(s) and std > STD_LIMIT else ""))
        lines.append(f"| {s}{tag} | " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Desviaciones que superan {STD_LIMIT} (de {b['n_checked']}): "
        + (
            "; ".join(f"{e['model']} en {e['scenario']} ({e['std']:.4f})" for e in b["exceeding"])
            if b["exceeding"]
            else "ninguna"
        )
        + ".",
        f"Resultado: {'se cumple' if b['holds'] else 'no se cumple'}.",
        "",
        "## Condición (c): consistencia frente a XGBoost G1",
        "",
        "| Escenario | XGBoost G1 | XGBoost G2 | GAT G3 | Ambos superan |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s, v in c["scenarios"].items():
        lines.append(
            f"| {s} | {v['mean_xgb_g1']:.4f} | {v['mean_xgb_g2']:.4f} | {v['mean_gat_g3']:.4f} | "
            f"{'sí' if v['both_exceed'] else 'no'} |"
        )
    lines += [
        "",
        f"Escenarios en que ambos superan: {c['n_met']} de {c['n_total']} (mínimo {c['minimum']}). "
        f"P(>= {c['n_met']} de {c['n_total']} | p = 0.5) = {c['sign_probability']:.4f}.",
        f"Resultado: {'se cumple' if c['holds'] else 'no se cumple'}.",
        "",
        "## Complementario (no es criterio): GAT G3 contra XGBoost G1",
        "",
        "Reducción del error y Wilcoxon bilateral pareado sobre las 15 mediciones; Holm con m = 9.",
        "",
        "| Escenario | Reducción del error | W | p | p ajustado (Holm) |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s, v in result["complementary"].items():
        lines.append(
            f"| {s} | {v['reduction']:+.4f} | {v['statistic']:.1f} | {v['p_value']:.4g} | {v['p_adjusted']:.4g} |"
        )
    h4 = result["h4"]
    lines += [
        "",
        "## Decisión",
        "",
        "H4 se cumple solo si se cumplen (a), (b) y (c).",
        "",
        "**Decisión: H4 se cumple.**"
        if h4["holds"]
        else "**Decisión: H4 no se cumple.** Condiciones que fallan: " + "; ".join(h4["failed"]) + ".",
        "",
        "## Limitación",
        "",
        LIMITATION,
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Lee las corridas, evalúa H4 y escribe el Markdown y el JSON."""
    parser = argparse.ArgumentParser(description="Análisis de H4 (sensibilidad en nueve escenarios).")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    result = analyze_h4(load_h4(args.runs_root))
    report = render(result)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analisis_h4.md").write_text(report, encoding="utf-8")
    (args.output / "analisis_h4.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.reconfigure(encoding="utf-8")
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
