"""Exporta las 12 fichas de alerta para la evaluación con contadores (paso P1 del plan de material).

Lee ``results/h3/alertas.parquet`` (alertas del GAT G3 explicadas) y las tablas del escenario, elige 6 alertas
verdaderas (2 por patrón: ring, chain, shared_representative) y 6 falsas con ``numpy.random.default_rng(42)``,
les asigna las letras A-L en grupos G1-G3 de 4 (2 verdaderas y 2 falsas) y escribe:

* ``fichas.json``: datos de la empresa, puntuación, red local y frase de cada ficha. No contiene etiqueta,
  patrón ni identificadores reales.
* ``clave_fichas.json``: por letra, posición del nodo, id real, etiqueta, patrón y puntuación real.

Uso: ``python scripts/exportar_fichas.py [--scenario data/synthetic/prev1_medio_s42]
[--alertas results/h3/alertas.parquet] [--alertas-extra results/h3/alertas_material.parquet]
[--output results/h3]``. Las falsas candidatas incluyen las de ``--alertas-extra`` si el archivo existe.
"""

from __future__ import annotations

import argparse
import json
import string
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from efd.experiments.assembly import load_scenario
from efd.features.base import FeatureContext
from efd.features.transactional import TransactionalFeatureBuilder
from efd.network import InvoiceNetwork, invoice_amounts

DEFAULT_SCENARIO = Path("data/synthetic/prev1_medio_s42")
DEFAULT_ALERTAS = Path("results/h3/alertas.parquet")
DEFAULT_ALERTAS_EXTRA = Path("results/h3/alertas_material.parquet")
DEFAULT_OUTPUT = Path("results/h3")
SEED = 42
EXPLAINER_SEED = "42"  # semilla del explicador cuyas 10 aristas principales se muestran
PATTERNS = ("ring", "chain", "shared_representative")
PER_PATTERN = 2
N_FALSE = 6
N_GROUPS = 3
MAX_NODES = 25
HOPS = 2  # num_layers del GAT G3 (supuesto de diseño de la configuración)
FALSE_PATTERN = "legitimo"
REQUIRED_COLUMNS = ("node_id", "pattern", "is_true", "score", "top_edges")

INVOICE_TYPES = ("invoices", "invoiced_by")
REP_TYPES = ("represents", "represented_by")
SIZE_LABELS = {"micro": "Micro", "pequena": "Pequeña", "mediana": "Mediana", "grande": "Grande"}

Node = tuple[str, int]  # ("t", posición de empresa) o ("r", posición de representante)


# ---------------------------------------------------------------- selección y letras


def parse_top_edges(raw: str, seed: str = EXPLAINER_SEED) -> list[list[Any]]:
    """Aristas ``[tipo, origen, destino]`` de la semilla ``seed`` desde la cadena JSON de ``alertas.parquet``."""
    return json.loads(raw).get(seed, [])


def combine_alertas(alertas: pd.DataFrame, extra: pd.DataFrame | None) -> pd.DataFrame:
    """Une las alertas de la partición 0 con las falsas adicionales (del extra solo se toman las falsas)."""
    if extra is None:
        return alertas
    extra_false = extra[~extra["is_true"].astype(bool)]
    return pd.concat([alertas, extra_false], ignore_index=True)


def select_alerts(alertas: pd.DataFrame, rng: np.random.Generator) -> tuple[list[dict], list[dict]]:
    """Elige 2 verdaderas por patrón y 6 falsas entre las alertas explicadas.

    Devuelve ``(verdaderas, falsas)``; las verdaderas siguen el orden de ``PATTERNS``. Solo se consideran
    alertas con aristas destacadas (``top_edges`` de la semilla 42 no vacío).
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in alertas.columns]
    if missing:
        raise ValueError(f"Faltan columnas en alertas: {missing}.")
    explained = alertas[[bool(parse_top_edges(raw)) for raw in alertas["top_edges"]]]

    def sample(frame: pd.DataFrame, size: int, what: str) -> list[dict]:
        if len(frame) < size:
            raise ValueError(f"Hay {len(frame)} alertas de {what}; se necesitan {size}.")
        rows = np.sort(rng.choice(np.arange(len(frame)), size=size, replace=False))
        return [frame.iloc[int(i)].to_dict() for i in rows]

    trues: list[dict] = []
    for pattern in PATTERNS:
        frame = explained[explained["is_true"].astype(bool) & (explained["pattern"] == pattern)]
        trues += sample(frame, PER_PATTERN, pattern)
    falses = sample(explained[~explained["is_true"].astype(bool)], N_FALSE, "falsas")
    return trues, falses


def assign_letters(
    trues: Sequence[dict], falses: Sequence[dict], rng: np.random.Generator
) -> tuple[list[tuple[str, dict]], dict[str, list[str]]]:
    """Reparte las 12 alertas en G1-G3 (2 verdaderas y 2 falsas cada una) y les pone letra A-L.

    Las letras siguen el orden de los grupos (G1 = A-D, G2 = E-H, G3 = I-L) y dentro de cada grupo el orden es
    aleatorio. Devuelve ``([(letra, alerta), ...], {"G1": [letras], ...})``.
    """
    if len(trues) != 2 * N_GROUPS or len(falses) != 2 * N_GROUPS:
        raise ValueError("Se necesitan 6 alertas verdaderas y 6 falsas.")
    order_true, order_false = rng.permutation(len(trues)), rng.permutation(len(falses))
    letters = iter(string.ascii_uppercase)
    labeled: list[tuple[str, dict]] = []
    groups: dict[str, list[str]] = {}
    for g in range(N_GROUPS):
        members = [trues[i] for i in order_true[2 * g : 2 * g + 2]] + [
            falses[i] for i in order_false[2 * g : 2 * g + 2]
        ]
        members = [members[i] for i in rng.permutation(len(members))]
        groups[f"G{g + 1}"] = []
        for alert in members:
            letter = next(letters)
            labeled.append((letter, alert))
            groups[f"G{g + 1}"].append(letter)
    return labeled, groups


# ---------------------------------------------------------------- datos de la empresa


def _pretty(text: str) -> str:
    text = str(text).replace("_", " ")
    return text[:1].upper() + text[1:]


def company_data(
    network: InvoiceNetwork, context: FeatureContext, positions: Sequence[int]
) -> dict[int, dict[str, Any]]:
    """Datos de ficha (redondeados) de las empresas en ``positions``, con las variables G1 de la tesis."""
    features = TransactionalFeatureBuilder().build(network, context)
    taxpayers = network.taxpayers.reset_index(drop=True)
    result = {}
    for position in positions:
        row = taxpayers.iloc[position]
        f = features.iloc[position]
        sales, purchases = float(f["sales_total"]), float(f["purchases_total"])
        result[int(position)] = {
            "tipo": _pretty(row["taxpayer_type"]),
            "tamano": SIZE_LABELS.get(str(row["size"]), _pretty(row["size"])),
            "sector": _pretty(row["sector"]),
            "antiguedad_anios": round(float(f["age_days"]) / 365.25, 1),
            "ventas_monto": float(round(sales)),
            "ventas_facturas": int(f["sales_count"]),
            "compras_monto": float(round(purchases)),
            "compras_facturas": int(f["purchases_count"]),
            "clientes": int(f["sales_counterparties"]),
            "proveedores": int(f["purchases_counterparties"]),
            "meses_activos": int(f["active_months"]),
            "compras_sobre_ventas": round(purchases / sales, 2) if sales > 0 else None,
            "concentracion_ventas": round(float(f["sales_herfindahl"]), 2),
        }
    return result


# ---------------------------------------------------------------- red local


class LocalGraph:
    """Índices de vecindad de la red (empresas por posición de ``taxpayers``; representantes por aparición)."""

    def __init__(self, network: InvoiceNetwork) -> None:
        ids = pd.Index(network.taxpayers["taxpayer_id"])
        invoices = network.invoices.assign(amount=invoice_amounts(network.invoices))
        pairs = invoices.groupby(["issuer_id", "receiver_id"], sort=True).size().rename("count").reset_index()
        self.out_count: dict[int, dict[int, int]] = defaultdict(dict)
        self.adjacent: dict[Node, set[Node]] = defaultdict(set)
        for i, r, c in zip(
            ids.get_indexer(pairs["issuer_id"]),
            ids.get_indexer(pairs["receiver_id"]),
            pairs["count"],
            strict=True,
        ):
            self.out_count[int(i)][int(r)] = int(c)
            self.adjacent[("t", int(i))].add(("t", int(r)))
            self.adjacent[("t", int(r))].add(("t", int(i)))
        links = network.representatives
        rep_ids = pd.Index(links["representative_id"].unique())
        self.reps_of: dict[int, set[int]] = defaultdict(set)
        self.companies_of: dict[int, set[int]] = defaultdict(set)
        for rep, tax in zip(
            rep_ids.get_indexer(links["representative_id"]),
            ids.get_indexer(links["taxpayer_id"]),
            strict=True,
        ):
            self.reps_of[int(tax)].add(int(rep))
            self.companies_of[int(rep)].add(int(tax))
            self.adjacent[("r", int(rep))].add(("t", int(tax)))
            self.adjacent[("t", int(tax))].add(("r", int(rep)))


def canonical_edges(top_edges: Sequence[Sequence[Any]]) -> set[tuple[str, int, int]]:
    """Aristas destacadas sin duplicar la inversa: ``("factura", emisor, receptor)`` o
    ``("representacion", representante, empresa)``."""
    result = set()
    for kind, src, dst in top_edges:
        if kind == "invoices":
            result.add(("factura", int(src), int(dst)))
        elif kind == "invoiced_by":
            result.add(("factura", int(dst), int(src)))
        elif kind == "represents":
            result.add(("representacion", int(src), int(dst)))
        elif kind == "represented_by":
            result.add(("representacion", int(dst), int(src)))
        else:
            raise ValueError(f"Tipo de arista desconocido: {kind!r}.")
    return result


def _endpoints(edge: tuple[str, int, int]) -> tuple[Node, Node]:
    kind, a, b = edge
    return (("t", a), ("t", b)) if kind == "factura" else (("r", a), ("t", b))


def select_nodes(
    graph: LocalGraph, center: int, highlighted: set[tuple[str, int, int]], max_nodes: int = MAX_NODES
) -> list[Node]:
    """Nodos del subgrafo (≤ ``max_nodes``): el centro, los extremos de las aristas destacadas y, con el
    espacio restante, vecinos a 1 y 2 saltos (primero los más cercanos y los más conectados con los ya
    elegidos). El centro va primero."""
    must = [("t", center)]
    for edge in sorted(highlighted):
        for node in _endpoints(edge):
            if node not in must:
                must.append(node)
    selected = must[:max_nodes]
    chosen = set(selected)
    distance = {("t", center): 0}
    frontier = [("t", center)]
    for hop in range(1, HOPS + 1):
        nxt = []
        for node in frontier:
            for other in graph.adjacent.get(node, ()):
                if other not in distance:
                    distance[other] = hop
                    nxt.append(other)
        frontier = nxt
    extras = [n for n in distance if n not in chosen]
    extras.sort(
        key=lambda n: (distance[n], -len(graph.adjacent.get(n, set()) & chosen), n[0], n[1]),
    )
    return selected + extras[: max(max_nodes - len(selected), 0)]


def build_network_view(
    graph: LocalGraph,
    center: int,
    highlighted: set[tuple[str, int, int]],
    letter: str,
    nodes: Sequence[Node] | None = None,
) -> tuple[dict[str, Any], dict[Node, str]]:
    """Red local anónima de la ficha: nodos ``N0..``, aristas entre ellos y marca ``destacada``."""
    nodes = list(nodes) if nodes is not None else select_nodes(graph, center, highlighted)
    node_id = {node: f"N{i}" for i, node in enumerate(nodes)}
    out_nodes, n_company, n_rep = [], 0, 0
    for node in nodes:
        if node == ("t", center):
            role, label = "empresa", f"Empresa {letter}"
        elif node[0] == "t":
            n_company += 1
            role, label = "vecina", f"Empresa vecina {n_company}"
        else:
            n_rep += 1
            role, label = "representante", f"Representante legal {n_rep}"
        out_nodes.append({"id": node_id[node], "rol": role, "etiqueta": label})
    edges = []
    for node in nodes:
        if node[0] == "t":
            for receiver, count in sorted(graph.out_count.get(node[1], {}).items()):
                target = ("t", receiver)
                if target in node_id and receiver != node[1]:
                    edges.append(
                        ("factura", node, target, count, ("factura", node[1], receiver) in highlighted)
                    )
        else:
            for tax in sorted(graph.companies_of.get(node[1], ())):
                target = ("t", tax)
                if target in node_id:
                    edges.append(
                        ("representacion", node, target, 0, ("representacion", node[1], tax) in highlighted)
                    )
    return (
        {
            "nodos": out_nodes,
            "aristas": [
                {
                    "origen": node_id[a],
                    "destino": node_id[b],
                    "tipo": kind,
                    "n_facturas": count,
                    "destacada": bool(flag),
                }
                for kind, a, b, count, flag in edges
            ],
        },
        node_id,
    )


# ---------------------------------------------------------------- frase


def _plural(n: int, singular: str, plural: str) -> str:
    return f"{n} {singular if n == 1 else plural}"


def build_phrase(
    graph: LocalGraph, center: int, highlighted: set[tuple[str, int, int]], nodes: Sequence[Node]
) -> str:
    """Frase de plantilla fija a partir de las aristas destacadas (sin juicio de fraude).

    * N = facturas de los pares de factura destacados; M = empresas distintas del centro que aparecen en ellos.
    * Circuito cerrado: ciclo dirigido entre las aristas de factura destacadas.
    * Cadena: sin ciclo, un camino dirigido de al menos 3 empresas entre ellas.
    * Representante compartido: una arista de representación destacada cuyo representante liga a ≥ 2 empresas
      del subgrafo; K = esas empresas sin contar al centro.
    """
    invoice_edges = sorted(e for e in highlighted if e[0] == "factura" and e[1] != e[2])
    digraph = nx.DiGraph([(a, b) for _, a, b in invoice_edges])
    n_invoices = sum(graph.out_count.get(a, {}).get(b, 0) for _, a, b in invoice_edges)
    neighbors = {n for _, a, b in invoice_edges for n in (a, b)} - {center}
    cycle = bool(invoice_edges) and not nx.is_directed_acyclic_graph(digraph)
    chain = bool(invoice_edges) and not cycle and nx.dag_longest_path_length(digraph) >= 2
    in_subgraph = {pos for kind, pos in nodes if kind == "t"}
    shared: set[int] = set()
    for kind, rep, _ in highlighted:
        if kind == "representacion":
            linked = graph.companies_of.get(rep, set()) & in_subgraph
            if len(linked) >= 2:
                shared |= linked
    shared.discard(center)
    parts = []
    if invoice_edges:
        parts.append(
            f"Las conexiones destacadas son {_plural(n_invoices, 'factura', 'facturas')} entre la empresa y "
            f"{_plural(len(neighbors), 'empresa vecina', 'empresas vecinas')}"
        )
        if cycle:
            parts.append(", que además se facturan entre sí formando un circuito cerrado")
        elif chain:
            parts.append(", que forman una secuencia de facturas en cadena")
        if shared:
            parts.append(
                f", y comparten representante legal con {_plural(len(shared), 'empresa', 'empresas')}"
            )
    elif shared:
        parts.append(
            f"Las conexiones destacadas comparten representante legal con {_plural(len(shared), 'empresa', 'empresas')}"
        )
    else:
        return "No hay conexiones destacadas entre empresas."
    return "".join(parts) + "."


# ---------------------------------------------------------------- orquestación


def export_fichas(
    network: InvoiceNetwork, context: FeatureContext, alertas: pd.DataFrame
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Devuelve ``(fichas, clave)`` listos para escribir como JSON."""
    rng = np.random.default_rng(SEED)
    trues, falses = select_alerts(alertas, rng)
    labeled, groups = assign_letters(trues, falses, rng)
    ids = pd.Index(network.taxpayers["taxpayer_id"])
    positions = {letter: int(ids.get_loc(alert["node_id"])) for letter, alert in labeled}
    data = company_data(network, context, list(positions.values()))
    graph = LocalGraph(network)
    fichas, clave = [], {}
    for letter, alert in labeled:
        center = positions[letter]
        highlighted = canonical_edges(parse_top_edges(alert["top_edges"]))
        nodes = select_nodes(graph, center, highlighted)
        red, _ = build_network_view(graph, center, highlighted, letter, nodes)
        fichas.append(
            {
                "letra": letter,
                "empresa": data[center],
                "puntuacion": int(round(float(alert["score"]) * 100)),
                "red": red,
                "frase": build_phrase(graph, center, highlighted, nodes),
            }
        )
        is_true = bool(alert["is_true"])
        clave[letter] = {
            "posicion_nodo": center,
            "id_real": str(alert["node_id"]),
            "etiqueta": "verdadera" if is_true else "falsa",
            "patron": str(alert["pattern"]) if is_true else FALSE_PATTERN,
            "puntuacion_real": float(alert["score"]),
        }
    return {"alertas": fichas, "grupos": groups}, clave


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Exporta las fichas de alerta para los contadores.")
    parser.add_argument("--scenario", type=Path, default=DEFAULT_SCENARIO)
    parser.add_argument("--alertas", type=Path, default=DEFAULT_ALERTAS)
    parser.add_argument("--alertas-extra", type=Path, default=DEFAULT_ALERTAS_EXTRA)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    scenario = load_scenario(args.scenario)
    extra = pd.read_parquet(args.alertas_extra) if args.alertas_extra.exists() else None
    alertas = combine_alertas(pd.read_parquet(args.alertas), extra)
    fichas, clave = export_fichas(scenario.network, scenario.feature_context(SEED), alertas)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, content in (("fichas.json", fichas), ("clave_fichas.json", clave)):
        (args.output / name).write_text(json.dumps(content, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Escritas {len(fichas['alertas'])} fichas en {args.output}")


if __name__ == "__main__":
    main()
