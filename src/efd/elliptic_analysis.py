"""Análisis estadístico por paso de las corridas sobre Elliptic (validación externa, descriptiva).

Lee ``results/elliptic/runs/<modelo>/seed_<semilla>.json``, arma la matriz de AUC-PR por paso (pasos de prueba
con ilícitos × siete modelos, promedio de las semillas) y aplica ``efd.experiments.analysis.analyze`` (Friedman y
tres Wilcoxon con Holm). Orden: ``python -m efd.elliptic_analysis [--output results/elliptic]``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from efd.elliptic_experiment import DEFAULT_OUTPUT, DEFAULT_SEEDS, run_path
from efd.evaluation.significance import error_reduction
from efd.experiments.analysis import ALPHA, MODELS, analyze

EARLY_STEPS = range(35, 43)
LATE_STEPS = range(43, 50)
LIMITATION = (
    "Los 15 pasos de prueba no son independientes (Demšar, 2006): los valores p son orientativos. Además, "
    "según la literatura, el desempeño puede caer tras el cierre del mercado oscuro en el paso 43; por eso se "
    "reporta el AUC-PR medio de los pasos 35–42 y 43–49 por modelo, de forma descriptiva."
)


def load_per_step(
    output: Path, seeds: Sequence[int] = DEFAULT_SEEDS
) -> tuple[np.ndarray, list[str], dict[str, dict[str, Any]]]:
    """Lee las corridas y devuelve ``(matriz_auc_pr, etiquetas, runs)``.

    La matriz tiene forma ``(pasos válidos, modelos)`` con el AUC-PR por paso promediado en las semillas; las filas
    siguen el orden de ``runs[etiqueta]["valid_steps"]``. ``runs[etiqueta]`` guarda ``records`` (por semilla),
    ``commits``, ``valid_steps`` y ``excluded_steps`` (pasos sin ilícitos).

    Raises:
        FileNotFoundError: si falta la corrida de algún (modelo, semilla).
        ValueError: si los modelos no tienen las mismas semillas o los mismos pasos válidos.
    """
    labels = list(MODELS)
    runs: dict[str, dict[str, Any]] = {}
    for label in labels:
        records: dict[int, dict[str, Any]] = {}
        for seed in seeds:
            path = run_path(Path(output), label, seed)
            if not path.exists():
                raise FileNotFoundError(f"Falta la corrida de {label} con la semilla {seed}: {path}.")
            records[int(seed)] = json.loads(path.read_text(encoding="utf-8"))
        valid = _steps(records, label, valid=True)
        excluded = _steps(records, label, valid=False)
        runs[label] = {
            "records": records,
            "commits": sorted({str(r.get("commit")) for r in records.values()}),
            "valid_steps": valid,
            "excluded_steps": excluded,
        }
    reference = runs[labels[0]]
    for label in labels[1:]:
        if runs[label]["valid_steps"] != reference["valid_steps"] or (
            runs[label]["excluded_steps"] != reference["excluded_steps"]
        ):
            raise ValueError(
                f"Los pasos válidos de {label} difieren de los de {labels[0]}; no hay parejas válidas."
            )
    if not reference["valid_steps"]:
        raise ValueError("Ningún paso de prueba tiene ilícitos; no hay mediciones por paso.")
    columns = [
        [
            float(np.mean([runs[label]["records"][seed]["per_step"][str(step)]["auc_pr"] for seed in seeds]))
            for step in reference["valid_steps"]
        ]
        for label in labels
    ]
    return np.column_stack(columns), labels, runs


def _steps(records: dict[int, dict[str, Any]], label: str, valid: bool) -> list[int]:
    """Pasos válidos (``valid=True``) o excluidos de un modelo; error si cambian entre semillas."""
    per_seed = [
        sorted(int(s) for s, v in r["per_step"].items() if (v["auc_pr"] is not None) == valid)
        for r in records.values()
    ]
    if any(steps != per_seed[0] for steps in per_seed):
        raise ValueError(f"Los pasos válidos de {label} difieren entre semillas.")
    return per_seed[0]


def _mean_std(values: Sequence[float]) -> tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def analyze_elliptic(
    matrix: np.ndarray, labels: list[str], runs: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Estadística por paso, métricas globales descriptivas y la respuesta a "¿se mantiene la conclusión?"."""
    reference = runs[labels[0]]
    steps = list(reference["valid_steps"])
    if matrix.shape != (len(steps), len(labels)):
        raise ValueError("La matriz no coincide con los pasos válidos y los modelos.")
    result = analyze(matrix, labels, expected_best_g1=None)
    result.pop("h1")  # validación externa: sin umbral ni decisión de hipótesis
    means = {label: m["mean"] for label, m in result["models"].items()}
    best = result["best"]

    global_metrics: dict[str, dict[str, float]] = {}
    for label in labels:
        records = list(runs[label]["records"].values())
        auc_mean, auc_std = _mean_std([r["global"]["auc_pr"] for r in records])
        f1_mean, f1_std = _mean_std([r["global"]["f1"] for r in records])
        global_metrics[label] = {
            "auc_pr_mean": auc_mean,
            "auc_pr_std": auc_std,
            "f1_mean": f1_mean,
            "f1_std": f1_std,
        }
    periods = {
        label: {
            "35-42": _period_mean(matrix[:, i], steps, EARLY_STEPS),
            "43-49": _period_mean(matrix[:, i], steps, LATE_STEPS),
        }
        for i, label in enumerate(labels)
    }
    selections = {
        label: {
            str(seed): {
                key: r.get(key)
                for key in (
                    "selected",
                    "params",
                    "oom_combos",
                    "fit_seconds",
                    "gpu_peak_mib",
                    "started_at",
                    "finished_at",
                )
            }
            for seed, r in runs[label]["records"].items()
        }
        for label in labels
    }
    commits = sorted({c for label in labels for c in runs[label]["commits"]})
    maintains = bool(means[best["G2"]] > means[best["G1"]] and means[best["G3"]] > means[best["G1"]])
    result.update(
        {
            "valid_steps": steps,
            "excluded_steps": list(reference["excluded_steps"]),
            "n_steps": len(steps),
            "step_auc_pr": {
                label: {str(step): float(matrix[j, i]) for j, step in enumerate(steps)}
                for i, label in enumerate(labels)
            },
            "global": global_metrics,
            "periods": periods,
            "selections": selections,
            "commits": commits,
            "commits_differ": len(commits) > 1,
            "maintains": {
                "holds": maintains,
                "mean_best_g1": means[best["G1"]],
                "mean_best_g2": means[best["G2"]],
                "mean_best_g3": means[best["G3"]],
                "reduction_g2_vs_g1": error_reduction(means[best["G1"]], means[best["G2"]]),
                "reduction_g3_vs_g1": error_reduction(means[best["G1"]], means[best["G3"]]),
                "p_adjusted_a": result["comparisons"][0]["p_adjusted"],
                "p_adjusted_b": result["comparisons"][1]["p_adjusted"],
            },
        }
    )
    return result


def _period_mean(column: np.ndarray, steps: list[int], period: range) -> float | None:
    values = [column[j] for j, step in enumerate(steps) if step in period]
    return float(np.mean(values)) if values else None


def _fmt(value: float | None, digits: int = 4) -> str:
    return "n/d" if value is None else f"{value:.{digits}f}"


def render(result: dict[str, Any]) -> str:
    """Informe en Markdown de la validación externa en Elliptic."""
    fried, maint = result["friedman"], result["maintains"]
    labels = list(result["models"])
    steps, excluded = result["valid_steps"], result["excluded_steps"]
    lines = [
        "# Validación externa en Elliptic",
        "",
        "Descriptiva: sin hipótesis ni umbral de aceptación. AUC-PR y F1 de la clase ilícita; "
        "media ± desviación de las semillas.",
        "",
    ]
    if result["commits_differ"]:
        lines += [
            f"**Aviso:** las corridas se hicieron con commits distintos: {', '.join(result['commits'])}.",
            "",
        ]
    else:
        lines += [f"Commit de las corridas: {result['commits'][0]}.", ""]
    lines += [
        "## Resultados globales (pasos 35–49)",
        "",
        "| Modelo | AUC-PR global | F1 global (descriptivo) |",
        "| --- | --- | --- |",
    ]
    for label in labels:
        g = result["global"][label]
        lines.append(
            f"| {label} | {g['auc_pr_mean']:.4f} ± {g['auc_pr_std']:.4f} | {g['f1_mean']:.4f} ± {g['f1_std']:.4f} |"
        )
    lines += [
        "",
        "## Pasos de prueba",
        "",
        f"Pasos excluidos por no tener ilícitos: {len(excluded)}"
        + (f" ({', '.join(str(s) for s in excluded)})." if excluded else "."),
        f"Pasos válidos usados en las mediciones pareadas: {len(steps)}.",
        "",
        "## AUC-PR por paso (promedio de semillas)",
        "",
        "| Paso | " + " | ".join(labels) + " |",
        "| --- |" + " --- |" * len(labels),
    ]
    for step in steps:
        cells = " | ".join(f"{result['step_auc_pr'][label][str(step)]:.4f}" for label in labels)
        lines.append(f"| {step} | {cells} |")
    lines += [
        "",
        "## Friedman",
        "",
        f"Estadístico = {fried['statistic']:.4f}, p = {fried['p_value']:.4g} "
        f"({'significativa' if fried['significant'] else 'no significativa'} con α = {ALPHA}).",
        "",
        "| Modelo | AUC-PR por paso (media) | Rango medio |",
        "| --- | --- | --- |",
    ]
    for label, m in result["models"].items():
        lines.append(f"| {label} | {m['mean']:.4f} | {m['mean_rank']:.2f} |")
    lines += [
        "",
        "## Comparaciones pareadas (Wilcoxon bilateral, corrección de Holm, m = 3)",
        "",
        f"Mejores por AUC-PR medio en Elliptic: G1 = {result['best']['G1']}, G2 = {result['best']['G2']}, "
        f"G3 = {result['best']['G3']}.",
        "",
        "| Comparación | A | B | Media A | Media B | Diferencia | W | p | p ajustado (Holm) |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for c in result["comparisons"]:
        lines.append(
            f"| {c['name']} | {c['a']} | {c['b']} | {c['mean_a']:.4f} | {c['mean_b']:.4f} | "
            f"{c['difference']:+.4f} | {c['statistic']:.1f} | {c['p_value']:.4g} | {c['p_adjusted']:.4g} |"
        )
    verdict = "se mantiene" if maint["holds"] else "no se mantiene"
    lines += [
        "",
        "## ¿Se mantiene la conclusión del escenario sintético?",
        "",
        f"AUC-PR medio por paso: mejor G1 ({result['best']['G1']}) = {maint['mean_best_g1']:.4f}; "
        f"mejor G2 ({result['best']['G2']}) = {maint['mean_best_g2']:.4f}; "
        f"mejor G3 ({result['best']['G3']}) = {maint['mean_best_g3']:.4f}.",
        "",
        f"Contexto: reducción del error del mejor G2 frente al mejor G1 = {maint['reduction_g2_vs_g1']:.4f}; "
        f"del mejor G3 frente al mejor G1 = {maint['reduction_g3_vs_g1']:.4f}; "
        f"p ajustado de (a) = {maint['p_adjusted_a']:.4g}; p ajustado de (b) = {maint['p_adjusted_b']:.4g}.",
        "",
        f"**La conclusión del escenario sintético {verdict}** (se mantiene si las medias del mejor G2 y del "
        "mejor G3 superan a la del mejor G1).",
        "",
        "## AUC-PR medio por periodo (descriptivo)",
        "",
        "| Modelo | Pasos 35–42 | Pasos 43–49 |",
        "| --- | --- | --- |",
    ]
    for label in labels:
        p = result["periods"][label]
        lines.append(f"| {label} | {_fmt(p['35-42'])} | {_fmt(p['43-49'])} |")
    lines += [
        "",
        "## Combinación elegida, memoria y tiempos",
        "",
        "| Modelo | Semilla | Combinación | Parámetros | oom | Ajuste (s) | Inicio | Fin |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for label in labels:
        for seed, s in result["selections"][label].items():
            oom = ", ".join(str(i) for i in s["oom_combos"]) if s["oom_combos"] else "ninguna"
            lines.append(
                f"| {label} | {seed} | {s['selected']} | {json.dumps(s['params'], ensure_ascii=False)} | {oom} | "
                f"{s['fit_seconds']} | {s['started_at']} | {s['finished_at']} |"
            )
    lines += ["", "## Limitación", "", LIMITATION, ""]
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Lee las corridas, calcula el análisis y escribe ``analisis_elliptic.{md,json}``."""
    parser = argparse.ArgumentParser(description="Análisis estadístico por paso de las corridas en Elliptic.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)

    matrix, labels, runs = load_per_step(args.output)
    result = analyze_elliptic(matrix, labels, runs)
    report = render(result)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "analisis_elliptic.md").write_text(report, encoding="utf-8")
    (args.output / "analisis_elliptic.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    sys.stdout.reconfigure(encoding="utf-8")  # consolas de Windows (cp1252) no tienen "α"
    print(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
