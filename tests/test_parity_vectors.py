"""The committed JavaScript reference vectors (web/test/vectors.json) must still be what the Python engine computes.

web/test/parity.mjs checks JavaScript == vectors; this checks Python == vectors, so together a change to either
engine that is not mirrored in the other fails a test.
"""
from __future__ import annotations

import json
from functools import lru_cache

import numpy as np
import pytest

from fcsim.data.provenance import ROOT
from fcsim.networks.payload import (inputs_from_payload, mc_meta_from_payload, network_from_payload,
                                    params_from_payload)
from fcsim.simulate import apply_intervention, apply_shocks, run_engine, systemic_importance
from fcsim.simulate.portable import run_monte_carlo_portable, summarize_portable
from fcsim.simulate.shocks import Shock

VEC = ROOT / "web" / "test" / "vectors.json"
NETS = ROOT / "web" / "data" / "networks"

pytestmark = pytest.mark.skipif(not VEC.exists(), reason="web/test/vectors.json not generated")


@lru_cache(maxsize=None)
def vectors() -> dict:
    return json.loads(VEC.read_text(encoding="utf-8"))


@lru_cache(maxsize=None)
def payload(file: str) -> dict:
    return json.loads((NETS / file).read_text(encoding="utf-8"))


def _close(a, b, rtol=1e-9, atol=1e-9):
    a = np.array([np.nan if v is None else v for v in a], float)
    b = np.array([np.nan if v is None else v for v in b], float)
    np.testing.assert_allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)


def engine_cases():
    return [pytest.param(c, id=f"{c['file']}::{c['label']}") for c in vectors()["engine"]] if VEC.exists() else []


@pytest.mark.parametrize("case", engine_cases())
def test_engine_case(case):
    p = payload(case["file"])
    inp = inputs_from_payload(p)
    if case.get("intervention"):
        kind, kw = case["intervention"]
        inp = apply_intervention(inp, kind, **kw)
    prm = params_from_payload(p, case["params"])
    st = apply_shocks(network_from_payload(p), inp, [Shock(**s) for s in case["shocks"]], prm)
    res = run_engine(inp, st, prm, record_history=False)
    R = case["result"]
    assert res.defaulted.astype(int).tolist() == R["defaulted"]
    assert res.default_round.tolist() == R["default_round"]
    assert res.cause == R["cause"]
    assert res.rounds == R["rounds"]
    fin = np.isfinite(inp.equity)
    _close(res.equity[fin], [v for v, f in zip(R["equity"], fin) if f], atol=1e-6)
    _close(res.capacity, R["capacity"], atol=1e-12)
    _close(res.activity, R["activity"], atol=1e-12)
    _close(res.prices, R["prices"], atol=1e-12)
    _close(res.unmet_liquidity, R["unmet"], atol=1e-6)
    sysd = res.system(inp, st)
    for k in ("n_defaults", "contagion_defaults", "rounds"):
        assert sysd[k] == R["system"][k]


def test_systemic_importance_vectors():
    for s in vectors()["si"]:
        p = payload(s["file"])
        si = systemic_importance(inputs_from_payload(p), params_from_payload(p))
        for k, v in si.items():
            _close(v, s[k])


def test_monte_carlo_vectors():
    for m in vectors()["mc"]:
        p = payload(m["file"])
        mc = run_monte_carlo_portable(inputs_from_payload(p), params_from_payload(p), m["cfg"], m["meta"])
        assert mc["n_defaults"] == m["n_defaults"]
        assert mc["contagion_defaults"] == m["contagion_defaults"]
        _close(mc["equity_loss_pct"], m["equity_loss_pct"], atol=1e-12)
        s = summarize_portable(mc, m["cfg"].get("systemic_threshold", 0.1))
        assert s["p_any_contagion"] == m["summary"]["p_any_contagion"]
        assert s["loss_q99"] == pytest.approx(m["summary"]["loss_q99"], abs=1e-12)


def test_monte_carlo_inputs_match_terminal():
    for file, meta in vectors()["mc_meta"].items():
        assert mc_meta_from_payload(payload(file)) == meta


def test_math_lab_reference_is_current():
    """The Math lab inputs and Python results in vectors.json are what fcsim.mathlab computes now."""
    from fcsim import mathlab
    stored = vectors()["math"]
    fresh = json.loads(json.dumps({"examples": mathlab.examples(), "reference": mathlab.reference()}))

    def same(a, b, path="math"):
        if isinstance(a, dict):
            assert set(a) == set(b), path
            for k in a:
                same(a[k], b[k], f"{path}.{k}")
        elif isinstance(a, list):
            assert len(a) == len(b), path
            for i, (x, y) in enumerate(zip(a, b)):
                same(x, y, f"{path}[{i}]")
        elif isinstance(a, float) or isinstance(b, float):
            assert a == pytest.approx(b, rel=1e-10, abs=1e-14), path
        else:
            assert a == b, path

    same(fresh, stored)
    terminal = json.loads((ROOT / "web" / "data" / "math.json").read_text(encoding="utf-8"))["examples"]
    assert json.loads(json.dumps(mathlab.examples())) == terminal
