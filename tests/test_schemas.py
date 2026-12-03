"""Every published file and every computed result validates against its JSON schema (schemas/*.schema.json)."""
from __future__ import annotations

import json

import pytest

jsonschema = pytest.importorskip("jsonschema")

from fcsim.data.provenance import ROOT  # noqa: E402
from fcsim.networks.payload import Catalog, importance, monte_carlo, simulate  # noqa: E402

SCHEMAS = ROOT / "schemas"


def validator(name: str):
    schema = json.loads((SCHEMAS / name).read_text(encoding="utf-8"))
    jsonschema.Draft202012Validator.check_schema(schema)
    return jsonschema.Draft202012Validator(schema)


def test_network_payloads():
    v = validator("network.schema.json")
    files = sorted((ROOT / "web" / "data" / "networks").glob("*.json"))
    assert files
    for f in files:
        p = json.loads(f.read_text(encoding="utf-8"))
        errs = sorted(v.iter_errors(p), key=str)
        assert not errs, f"{f.name}: {errs[0].message} at {list(errs[0].path)}"
        n = len(p["nodes"])
        assert all(e["s"] < n and e["t"] < n for e in p["edges"])
        assert len(p["engine"]["ids"]) == len(p["agents"])


def test_experiment_results_and_index():
    v = validator("experiment-result.schema.json")
    reg = json.loads((ROOT / "results" / "experiments.json").read_text(encoding="utf-8"))
    validator("experiment-index.schema.json").validate(reg)
    for eid, e in reg["experiments"].items():
        d = json.loads((ROOT / e["path"]).read_text(encoding="utf-8"))
        v.validate(d)
        assert d["experiment_id"] == eid
        for t in d["tables"]:
            assert (ROOT / "results" / eid / t).exists(), f"{eid}: table {t} missing"


def test_computed_results():
    cat = Catalog()
    ln = cat.load("us-banks-2022")
    validator("scenario-result.schema.json").validate(
        simulate(ln, [{"type": "interest_rate_shock", "bp": 280}], {"run_rate": 0.5}))
    validator("montecarlo-result.schema.json").validate(
        monte_carlo(cat.load("synthetic-core_periphery"), {"n_paths": 40}, include_paths=True))
    validator("importance-result.schema.json").validate(importance(cat.load("synthetic-scale_free")))


def test_project_metadata():
    p = json.loads((ROOT / "project.json").read_text(encoding="utf-8"))
    assert p["schema"] == "rasmus-quant.project/1"
    reg = json.loads((ROOT / "results" / "experiments.json").read_text(encoding="utf-8"))["experiments"]
    assert {e["id"] for e in p["experiments"]} == set(reg)
    for o in p["outputs"]:
        if o["schema"].startswith("schemas/"):
            assert (ROOT / o["schema"]).exists(), o["schema"]
    rts = json.loads((ROOT / "results" / "rts_experiments.json").read_text(encoding="utf-8"))
    assert {x["experiment_id"] for x in rts} == set(reg)
