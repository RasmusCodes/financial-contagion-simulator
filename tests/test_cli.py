"""Command line: parsing, outputs with provenance, determinism and error handling."""
from __future__ import annotations

import csv
import json

import pytest

from fcsim.cli import main, parse_intervention, parse_params, parse_shock
from fcsim.networks.payload import Catalog, monte_carlo, simulate


def test_parse_shock_forms():
    assert parse_shock("interest_rate_shock:bp=280") == {"type": "interest_rate_shock", "bp": 280.0}
    assert parse_shock("supplier_disruption:targets=TSM,ASML:severity=0.5") == {
        "type": "supplier_disruption", "targets": ["TSM", "ASML"], "severity": 0.5}
    assert parse_shock('{"type": "bank_failure", "targets": ["US"]}') == {"type": "bank_failure", "targets": ["US"]}


def test_parse_params_and_intervention():
    assert parse_params(["lgd=0.4", "channels=credit,funding", "technology=leontief", "max_rounds=10"]) == {
        "lgd": 0.4, "channels": ["credit", "funding"], "technology": "leontief", "max_rounds": 10}
    assert parse_intervention("capital_uniform:amount=0.25") == {"kind": "capital_uniform", "amount": 0.25}
    assert parse_intervention("dual_sourcing:targets=TSM:factor=0.5") == {"kind": "dual_sourcing", "targets": ["TSM"], "factor": 0.5}


def test_networks_lists_catalog(capsys):
    assert main(["networks"]) == 0
    out = capsys.readouterr().out
    for e in Catalog().list():
        assert e["id"] in out


def test_simulate_writes_json_and_csv_with_provenance(tmp_path, capsys):
    out, nodes = tmp_path / "r.json", tmp_path / "nodes.csv"
    assert main(["simulate", "synthetic-core_periphery", "--preset", "0", "--out", str(out), "--csv", str(nodes)]) == 0
    res = json.loads(out.read_text())
    assert res["schema"] == "fcsim.scenario-result/1"
    assert res["run_id"].startswith("scenario-") and len(res["network"]["sha256"]) == 64
    assert res["model_version"] and res["created_at_utc"].endswith("Z")
    rows = list(csv.DictReader(nodes.open()))
    assert len(rows) == len(res["nodes"])
    assert {r["run_id"] for r in rows} == {res["run_id"]}
    assert {r["network_sha256"] for r in rows} == {res["network"]["sha256"]}
    assert "defaults" in capsys.readouterr().out


def test_cli_matches_library_and_is_deterministic(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    for f in (a, b):
        assert main(["montecarlo", "synthetic-scale_free", "--paths", "80", "--seed", "5", "--out", str(f)]) == 0
    ra, rb = json.loads(a.read_text()), json.loads(b.read_text())
    assert ra["run_id"] == rb["run_id"] and ra["summary"] == rb["summary"]
    lib = monte_carlo(Catalog().load("synthetic-scale_free"), {"n_paths": 80, "seed": 5})
    assert lib["summary"] == ra["summary"]


def test_same_request_same_run_id():
    ln = Catalog().load("bis-banks")
    r1 = simulate(ln, [{"type": "bank_failure", "targets": ["US"]}], {"lgd": 1.0})
    r2 = simulate(ln, [{"type": "bank_failure", "targets": ["US"]}], {"lgd": 1.0})
    r3 = simulate(ln, [{"type": "bank_failure", "targets": ["US"]}], {"lgd": 0.5})
    assert r1["run_id"] == r2["run_id"] != r3["run_id"]
    assert r1["system"] == r2["system"]


@pytest.mark.parametrize("args", [
    ["simulate", "bis-banks", "--shock", "no_such_shock"],
    ["simulate", "bis-banks", "--shock", "bank_failure:targets=XX"],
    ["simulate", "bis-banks", "--shock", "bank_failure:targets=US", "--param", "nope=1"],
    ["simulate", "no-such-network", "--shock", "bank_failure"],
    ["simulate", "bis-banks"],
    ["montecarlo", "bis-banks", "--paths", "0"],
])
def test_bad_input_exits_2(args, capsys):
    assert main(args) == 2
    assert capsys.readouterr().err


def test_experiments_registry(capsys):
    assert main(["experiments"]) == 0
    assert "FCS-A-us-banks-2023" in capsys.readouterr().out
