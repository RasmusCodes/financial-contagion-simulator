"""HTTP API: responses equal the library's, validation errors are 4xx, files are served only from the registry."""
from __future__ import annotations

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from fcsim.api.app import app  # noqa: E402
from fcsim.networks.payload import Catalog, monte_carlo, simulate  # noqa: E402

client = TestClient(app)


def test_health_and_index():
    r = client.get("/api/v1/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    idx = client.get("/api/v1").json()
    assert "/api/v1/simulate" in idx["endpoints"] and idx["model_version"]


def test_networks_and_details():
    nets = client.get("/api/v1/networks").json()
    assert {n["id"] for n in nets} == {e["id"] for e in Catalog().list()}
    d = client.get("/api/v1/networks/us-banks-2022").json()
    assert d["schema"] == "fcsim.web-network/1" and len(d["sha256"]) == 64 and d["presets"]
    nodes = client.get("/api/v1/networks/us-banks-2022/nodes").json()
    assert nodes and {"id", "name", "kind", "attrs"} <= set(nodes[0])
    levels = client.get("/api/v1/catalog/verification").json()
    ver = client.get("/api/v1/networks/industrial-semis/edges", params={"verification": "verified"}).json()
    assert ver and all(e["verification"] in levels["verified"] for e in ver)
    anon = client.get("/api/v1/networks/industrial-semis/edges", params={"verification": "filed_anonymized"}).json()
    assert anon and all(e["verification"] == "filed_anonymized" for e in anon)
    assert client.get("/api/v1/networks/industrial-semis/edges", params={"verification": "rumour"}).status_code == 422


def test_catalogs():
    assert "bank_failure" in client.get("/api/v1/catalog/shocks").json()
    assert "compression" in client.get("/api/v1/catalog/interventions").json()
    prm = client.get("/api/v1/catalog/params").json()
    assert prm["lgd"]["default"] == 0.6 and prm["lgd"]["description"]


def test_simulate_equals_library():
    body = {"network": "us-banks-2022", "preset": "runs"}
    r = client.post("/api/v1/simulate", json=body)
    assert r.status_code == 200, r.text
    api = r.json()
    ln = Catalog().load("us-banks-2022")
    lib = simulate(ln, [{"type": "interest_rate_shock", "bp": 280}], {"run_rate": 0.5, "run_trigger": 0.5})
    assert api["system"] == lib["system"]
    assert api["run_id"] == lib["run_id"]
    assert api["schema"] == "fcsim.scenario-result/1" and api["network"]["sha256"] == ln.sha256


def test_simulate_with_intervention():
    first = client.get("/api/v1/networks/synthetic-core_periphery/nodes").json()[0]["id"]
    body = {"network": "synthetic-core_periphery", "shocks": [{"type": "bank_failure", "targets": [first]}],
            "intervention": {"kind": "capital_uniform", "amount": 0.5}}
    r = client.post("/api/v1/simulate", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["extra_capital"] > 0


def test_montecarlo_equals_library_and_is_seeded():
    body = {"network": "synthetic-scale_free", "config": {"n_paths": 60, "seed": 3}}
    a = client.post("/api/v1/montecarlo", json=body).json()
    b = client.post("/api/v1/montecarlo", json=body).json()
    assert a["summary"] == b["summary"] and a["run_id"] == b["run_id"]
    lib = monte_carlo(Catalog().load("synthetic-scale_free"), {"n_paths": 60, "seed": 3})
    assert a["summary"] == lib["summary"]
    c = client.post("/api/v1/montecarlo", json={**body, "include_paths": True}).json()
    assert len(c["paths"]["equity_loss_pct"]) == 60


@pytest.mark.parametrize("body,code", [
    ({"network": "nope", "shocks": [{"type": "bank_failure"}]}, 404),
    ({"network": "bis-banks", "shocks": [{"type": "meteor"}]}, 422),
    ({"network": "bis-banks", "shocks": [{"type": "bank_failure", "targets": ["XX"]}]}, 422),
    ({"network": "bis-banks", "shocks": [{"type": "bank_failure", "targets": ["US"]}], "params": {"nope": 1}}, 422),
    ({"network": "bis-banks"}, 422),
    ({"network": "bis-banks", "preset": "no such preset"}, 404),
])
def test_simulate_errors(body, code):
    assert client.post("/api/v1/simulate", json=body).status_code == code


def test_montecarlo_limits():
    r = client.post("/api/v1/montecarlo", json={"network": "bis-banks", "config": {"n_paths": 10 ** 6}})
    assert r.status_code == 422


def test_experiments_and_tables():
    reg = client.get("/api/v1/experiments").json()
    assert reg["schema"] == "fcsim.experiment-index/1"
    eid = "FCS-S1-gai-kapadia-window"
    res = client.get(f"/api/v1/experiments/{eid}").json()
    assert res["experiment_id"] == eid and res["model_version"]
    assert client.get(f"/api/v1/experiments/{eid}/manifest").json()["schema"].startswith("qros.run-manifest")
    tables = client.get(f"/api/v1/experiments/{eid}/tables").json()
    assert "window" in tables
    csv = client.get(f"/api/v1/experiments/{eid}/tables/window.csv")
    assert csv.status_code == 200 and csv.text.splitlines()[0]
    assert client.get("/api/v1/experiments/NOPE").status_code == 404
    assert client.get(f"/api/v1/experiments/{eid}/tables/..%2F..%2Fpyproject").status_code == 404
