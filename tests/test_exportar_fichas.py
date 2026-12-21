"""Pruebas de scripts/exportar_fichas.py con una red y unas alertas sintéticas."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from efd.features.base import FeatureContext
from efd.network import InvoiceNetwork

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "exportar_fichas.py"
spec = importlib.util.spec_from_file_location("exportar_fichas", SCRIPT)
ef = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ef)

N = 40
CONTEXT = FeatureContext(pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31"), 42)


def make_network() -> InvoiceNetwork:
    rng = np.random.default_rng(0)
    ids = [f"E{i:03d}" for i in range(N)]
    taxpayers = pd.DataFrame(
        {
            "taxpayer_id": ids,
            "taxpayer_type": ["sociedad" if i % 2 else "persona_natural" for i in range(N)],
            "sector": ["comercio"] * N,
            "province": ["Pichincha"] * N,
            "start_date": pd.to_datetime(["2020-03-01"] * N),
            "size": ["pequena"] * N,
            "is_shell": [0] * N,
            "pattern": [None] * N,
        }
    )
    rows = []
    # circuito 0 -> 1 -> 2 -> 0, cadena 3 -> 4 -> 5, y ruido
    pairs = [(0, 1), (1, 2), (2, 0), (3, 4), (4, 5)] + [
        (int(a), int(b)) for a, b in rng.integers(6, N, size=(120, 2)) if a != b
    ]
    pairs += [(0, 7), (7, 0), (0, 8)]
    for k, (a, b) in enumerate(pairs):
        day = pd.Timestamp("2025-01-01") + pd.Timedelta(days=int(rng.integers(0, 360)))
        rows.append((f"F{k}", ids[a], ids[b], day, 100.0 + k, 0.0, 15.0, 115.0 + k))
    invoices = pd.DataFrame(
        rows,
        columns=[
            "invoice_id",
            "issuer_id",
            "receiver_id",
            "issue_date",
            "subtotal_0",
            "subtotal_15",
            "vat",
            "total",
        ],
    )
    reps = pd.DataFrame(
        {
            "representative_id": ["R9", "R9", "R9", "R1", "R2"],
            "taxpayer_id": [ids[0], ids[10], ids[11], ids[3], ids[20]],
        }
    )
    return InvoiceNetwork(taxpayers, invoices, reps)


def edges_of(network: InvoiceNetwork, node: int, extra: list | None = None) -> str:
    ids = pd.Index(network.taxpayers["taxpayer_id"])
    inv = network.invoices
    rows = []
    for a, b in zip(ids.get_indexer(inv["issuer_id"]), ids.get_indexer(inv["receiver_id"]), strict=True):
        if node in (a, b) and [int(a), int(b)] not in [r[1:] for r in rows]:
            rows.append(["invoices", int(a), int(b)])
    rows = rows[:10] + (extra or [])
    return json.dumps({"42": rows[:10], "43": []})


def make_alertas(network: InvoiceNetwork) -> pd.DataFrame:
    rows = []
    node = 0
    for pattern in ef.PATTERNS:
        for _ in range(4):
            rows.append((node, True, pattern))
            node += 1
    for _ in range(9):
        rows.append((node, False, "legitimo"))
        node += 1
    return pd.DataFrame(
        {
            "node_id": [f"E{n:03d}" for n, _, _ in rows],
            "pattern": [p for _, _, p in rows],
            "is_true": [t for _, t, _ in rows],
            "score": [0.5 + 0.0123 * n for n, _, _ in rows],
            "auc_by_seed": ["[]"] * len(rows),
            "top_edges": [edges_of(network, n) for n, _, _ in rows],
        }
    )


@pytest.fixture(scope="module")
def network() -> InvoiceNetwork:
    return make_network()


@pytest.fixture(scope="module")
def exported(network):
    return ef.export_fichas(network, CONTEXT, make_alertas(network))


def test_select_six_and_six_two_per_pattern(network):
    trues, falses = ef.select_alerts(make_alertas(network), np.random.default_rng(42))
    assert len(trues) == 6 and len(falses) == 6
    assert [t["pattern"] for t in trues].count("ring") == 2
    assert sorted(t["pattern"] for t in trues) == sorted([*ef.PATTERNS, *ef.PATTERNS])
    assert all(t["is_true"] for t in trues) and not any(f["is_true"] for f in falses)


def test_select_is_deterministic(network):
    alertas = make_alertas(network)
    a = ef.select_alerts(alertas, np.random.default_rng(42))
    b = ef.select_alerts(alertas, np.random.default_rng(42))
    assert [r["node_id"] for r in a[0] + a[1]] == [r["node_id"] for r in b[0] + b[1]]


def test_select_raises_when_not_enough(network):
    alertas = make_alertas(network)
    alertas = alertas[alertas["pattern"] != "chain"]
    with pytest.raises(ValueError, match="chain"):
        ef.select_alerts(alertas, np.random.default_rng(42))


def test_select_requires_columns(network):
    with pytest.raises(ValueError, match="score"):
        ef.select_alerts(make_alertas(network).drop(columns="score"), np.random.default_rng(42))


def test_groups_have_four_with_two_and_two(exported):
    fichas, clave = exported
    groups = fichas["grupos"]
    assert list(groups) == ["G1", "G2", "G3"]
    assert sum(groups.values(), []) == list("ABCDEFGHIJKL")
    for letters in groups.values():
        assert len(letters) == 4
        labels = [clave[letter]["etiqueta"] for letter in letters]
        assert labels.count("verdadera") == 2 and labels.count("falsa") == 2
    assert [a["letra"] for a in fichas["alertas"]] == list("ABCDEFGHIJKL")


def test_fichas_have_no_labels_or_patterns_or_real_ids(exported):
    fichas, _ = exported
    text = json.dumps(fichas, ensure_ascii=False)
    for forbidden in (
        "verdadera",
        "falsa",
        "legitimo",
        "ring",
        "chain",
        "shared_representative",
        "is_true",
        "E0",
    ):
        assert forbidden not in text
    assert "R9" not in text


def test_clave_content(exported, network):
    fichas, clave = exported
    scores = {a["letra"]: a["puntuacion"] for a in fichas["alertas"]}
    assert list(clave) == list("ABCDEFGHIJKL")
    for letter, entry in clave.items():
        assert set(entry) == {"posicion_nodo", "id_real", "etiqueta", "patron", "puntuacion_real"}
        assert network.taxpayers["taxpayer_id"].iloc[entry["posicion_nodo"]] == entry["id_real"]
        assert scores[letter] == round(entry["puntuacion_real"] * 100)
        if entry["etiqueta"] == "falsa":
            assert entry["patron"] == "legitimo"
        else:
            assert entry["patron"] in ef.PATTERNS
    patterns = [e["patron"] for e in clave.values() if e["etiqueta"] == "verdadera"]
    assert all(patterns.count(p) == 2 for p in ef.PATTERNS)


def test_ficha_format(exported):
    fichas, _ = exported
    ficha = fichas["alertas"][0]
    assert set(ficha) == {"letra", "empresa", "puntuacion", "red", "frase"}
    assert set(ficha["empresa"]) == {
        "tipo", "tamano", "sector", "antiguedad_anios", "ventas_monto", "ventas_facturas", "compras_monto",
        "compras_facturas", "clientes", "proveedores", "meses_activos", "compras_sobre_ventas", "concentracion_ventas",
    }  # fmt: skip
    assert isinstance(ficha["puntuacion"], int) and 0 <= ficha["puntuacion"] <= 100
    nodes = ficha["red"]["nodos"]
    assert nodes[0] == {"id": "N0", "rol": "empresa", "etiqueta": f"Empresa {ficha['letra']}"}
    assert len(nodes) <= ef.MAX_NODES
    ids = {n["id"] for n in nodes}
    assert all(e["origen"] in ids and e["destino"] in ids for e in ficha["red"]["aristas"])
    assert any(e["destacada"] for e in ficha["red"]["aristas"])
    assert ficha["frase"].startswith("Las conexiones destacadas")
    json.dumps(fichas)


def test_company_data_values(network):
    data = ef.company_data(network, CONTEXT, [0])[0]
    assert data["tipo"] == "Persona natural" and data["tamano"] == "Pequeña" and data["sector"] == "Comercio"
    assert data["antiguedad_anios"] == pytest.approx(5.8, abs=0.05)
    inv = network.invoices
    sales = inv[inv["issuer_id"] == "E000"]
    assert data["ventas_facturas"] == len(sales)
    assert data["ventas_monto"] == round(sales["subtotal_0"].sum() + sales["subtotal_15"].sum())
    assert data["clientes"] == sales["receiver_id"].nunique()
    assert 0 < data["concentracion_ventas"] <= 1


def test_subgraph_limit_and_priority(network):
    graph = ef.LocalGraph(network)
    highlighted = ef.canonical_edges([["invoices", 0, 1], ["invoiced_by", 0, 2]])  # (1,0)? ver abajo
    nodes = ef.select_nodes(graph, 0, highlighted, max_nodes=25)
    assert nodes[0] == ("t", 0) and len(nodes) <= 25 and len(set(nodes)) == len(nodes)
    for edge in highlighted:
        for end in ef._endpoints(edge):
            assert end in nodes
    small = ef.select_nodes(graph, 0, highlighted, max_nodes=4)
    assert len(small) == 4 and small[0] == ("t", 0)


def test_canonical_edges_merges_inverse():
    got = ef.canonical_edges(
        [["invoices", 1, 2], ["invoiced_by", 2, 1], ["represents", 3, 4], ["represented_by", 4, 3]]
    )
    assert got == {("factura", 1, 2), ("representacion", 3, 4)}


def test_phrase_cycle(network):
    graph = ef.LocalGraph(network)
    highlighted = ef.canonical_edges([["invoices", 0, 1], ["invoices", 1, 2], ["invoices", 2, 0]])
    nodes = ef.select_nodes(graph, 0, highlighted)
    phrase = ef.build_phrase(graph, 0, highlighted, nodes)
    assert phrase == (
        "Las conexiones destacadas son 3 facturas entre la empresa y 2 empresas vecinas, que además se "
        "facturan entre sí formando un circuito cerrado."
    )


def test_phrase_chain_and_no_cycle(network):
    graph = ef.LocalGraph(network)
    highlighted = ef.canonical_edges([["invoices", 3, 4], ["invoices", 4, 5]])
    nodes = ef.select_nodes(graph, 3, highlighted)
    phrase = ef.build_phrase(graph, 3, highlighted, nodes)
    assert phrase == (
        "Las conexiones destacadas son 2 facturas entre la empresa y 2 empresas vecinas, que forman una "
        "secuencia de facturas en cadena."
    )


def test_phrase_two_edges_is_neither_cycle_nor_chain(network):
    graph = ef.LocalGraph(network)
    highlighted = ef.canonical_edges([["invoices", 0, 8]])
    phrase = ef.build_phrase(graph, 0, highlighted, ef.select_nodes(graph, 0, highlighted))
    assert phrase == "Las conexiones destacadas son 1 factura entre la empresa y 1 empresa vecina."


def test_phrase_shared_representative(network):
    graph = ef.LocalGraph(network)
    # R9 (posición de representante 0) liga a las empresas 0, 10 y 11
    highlighted = ef.canonical_edges([["invoices", 0, 8], ["represents", 0, 0], ["represents", 0, 10]])
    nodes = ef.select_nodes(graph, 0, highlighted)
    phrase = ef.build_phrase(graph, 0, highlighted, nodes)
    assert phrase.endswith(
        ", y comparten representante legal con 2 empresas."
    )  # 10 y 11 (11 por el subgrafo)
    only_rep = ef.canonical_edges([["represents", 0, 0], ["represents", 0, 10]])
    phrase = ef.build_phrase(graph, 0, only_rep, ef.select_nodes(graph, 0, only_rep))
    assert phrase.startswith("Las conexiones destacadas comparten representante legal con ")


def test_phrase_representative_with_single_company_is_ignored(network):
    graph = ef.LocalGraph(network)
    highlighted = ef.canonical_edges(
        [["invoices", 3, 4], ["represents", 1, 3]]
    )  # R1 liga solo a la empresa 3
    phrase = ef.build_phrase(graph, 3, highlighted, ef.select_nodes(graph, 3, highlighted))
    assert "representante" not in phrase


def test_main_writes_files(tmp_path, network, monkeypatch):
    alertas = make_alertas(network)
    alertas_path = tmp_path / "alertas.parquet"
    alertas.to_parquet(alertas_path, index=False)

    class FakeScenario:
        pass

    scenario = FakeScenario()
    scenario.network = network
    scenario.feature_context = lambda seed: CONTEXT
    monkeypatch.setattr(ef, "load_scenario", lambda path: scenario)
    out = tmp_path / "salida"
    ef.main(
        [
            "--scenario",
            str(tmp_path),
            "--alertas",
            str(alertas_path),
            "--alertas-extra",
            str(tmp_path / "no_existe.parquet"),
            "--output",
            str(out),
        ]
    )
    fichas = json.loads((out / "fichas.json").read_text(encoding="utf-8"))
    clave = json.loads((out / "clave_fichas.json").read_text(encoding="utf-8"))
    assert len(fichas["alertas"]) == 12 and len(clave) == 12


def _extra_false(network, n):
    frame = make_alertas(network)
    frame = frame[~frame["is_true"]].head(n).copy()
    frame["node_id"] = [f"X{i:03d}" for i in range(len(frame))]
    frame["fold"] = 1
    return frame


def test_combine_alertas_adds_only_false_from_extra(network):
    base = make_alertas(network)
    extra = _extra_false(network, 3)
    extra.loc[extra.index[0], "is_true"] = True
    combined = ef.combine_alertas(base, extra)
    assert len(combined) == len(base) + 2
    assert ef.combine_alertas(base, None) is base


def test_select_joins_false_alerts_from_both_origins(network):
    base = make_alertas(network)
    base = base[base["is_true"] | (base.index < 12 + 2)]  # solo 2 falsas en la partición 0
    with pytest.raises(ValueError, match="falsas"):
        ef.select_alerts(base, np.random.default_rng(42))
    combined = ef.combine_alertas(base, _extra_false(network, 4))
    _, falses = ef.select_alerts(combined, np.random.default_rng(42))
    assert len(falses) == 6
    assert any(str(f["node_id"]).startswith("X") for f in falses)


def test_main_uses_alertas_extra_when_present(tmp_path, network, monkeypatch):
    base = make_alertas(network)
    base = base[base["is_true"] | (base.index < 12 + 2)]
    base.to_parquet(tmp_path / "alertas.parquet", index=False)
    extra = _extra_false(network, 4)
    extra["node_id"] = ["E015", "E016", "E017", "E018"]  # nodos existentes en la red de prueba
    extra.to_parquet(tmp_path / "extra.parquet", index=False)

    class FakeScenario:
        pass

    scenario = FakeScenario()
    scenario.network = network
    scenario.feature_context = lambda seed: CONTEXT
    monkeypatch.setattr(ef, "load_scenario", lambda path: scenario)
    args = ["--scenario", str(tmp_path), "--alertas", str(tmp_path / "alertas.parquet")]
    out = tmp_path / "salida"
    # Sin el archivo extra, faltan falsas.
    with pytest.raises(ValueError, match="falsas"):
        ef.main([*args, "--alertas-extra", str(tmp_path / "no_existe.parquet"), "--output", str(out)])
    ef.main([*args, "--alertas-extra", str(tmp_path / "extra.parquet"), "--output", str(out)])
    clave = json.loads((out / "clave_fichas.json").read_text(encoding="utf-8"))
    assert len(clave) == 12
