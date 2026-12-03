"""HTTP API over the simulator: networks, scenarios, Monte Carlo, systemic importance and the research registry.

Read-only except for computation: nothing a request does is stored. Every computed result carries its schema id,
run id, UTC time, model version and the sha256 of the network file it used (see docs/API.md, docs/SCHEMAS.md).

  uvicorn fcsim.api.app:app --port 8000        or        fcsim serve --port 8000
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field

from .._version import MODEL_VERSION, __version__
from ..data.provenance import ROOT
from ..graph.network import VERIFICATION, VERIFIED_LEVELS
from ..networks.payload import MC_DEFAULTS, Catalog, importance, monte_carlo, preset_request, simulate
from ..simulate.engine import EngineParams
from ..simulate.shocks import INTERVENTIONS, SHOCK_TYPES

API_MAX_PATHS = 5000

PARAM_DOCS = {
    "lgd": "loss given default on credit exposures (0-1)",
    "horizon_years": "how long lost revenue keeps hitting profits, years",
    "disruption_weeks": "length of supply disruptions, weeks (compared with inventory buffers)",
    "replacement": "share of a lost customer's purchases that other customers replace (0-1)",
    "technology": "'linear' (partial substitution of inputs) or 'leontief' (bottleneck)",
    "rollover_loss": "share of funding from a failed lender that is not replaced (0-1)",
    "run_trigger": "share of equity lost that triggers a run on runnable funding",
    "run_rate": "share of runnable funding withdrawn in a run (0 = runs off)",
    "receivable_days": "trade credit: supplier exposure = sales x days / 365",
    "default_drawn_share": "share of a credit facility assumed drawn when not disclosed",
    "default_input_share": "input share of a supply link when none is disclosed",
    "default_criticality": "share of a supplier's input that cannot be replaced in the window",
    "depth_scale": "multiplies every asset class's market depth (higher = more liquid markets)",
    "channels": "active channels: credit, funding, supply, demand, equity, fire_sale",
    "max_rounds": "maximum propagation rounds", "tol": "numerical tolerance",
}


def _results_dir() -> Path:
    return Path(os.environ.get("FCSIM_RESULTS_DIR") or ROOT / "results")


@lru_cache(maxsize=1)
def catalog() -> Catalog:
    return Catalog()


def _load(key: str):
    try:
        return catalog().load(key)
    except KeyError as e:
        raise HTTPException(404, str(e.args[0])) from None


class ShockSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")
    type: Literal["bank_failure", "corporate_bankruptcy", "supplier_disruption", "liquidity_shock",
                  "interest_rate_shock", "commodity_shock", "semiconductor_shortage", "credit_market_freeze"]
    targets: list[str] = Field(default_factory=list, description="node ids; empty = rule-based (all nodes / sector)")
    severity: float = Field(1.0, description="share (0-1) for capacity / liquidity shocks; signed price move for commodities")
    bp: float = Field(0.0, description="parallel rate rise in basis points (interest_rate_shock)")
    commodity: str = ""
    sector: str = ""
    label: str = ""


class Intervention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["capital_uniform", "capital_targeted", "exposure_cap", "compression", "liquidity_backstop",
                  "dual_sourcing", "inventory_buffer", "deposit_guarantee"]
    amount: float | None = None
    cap: float | None = None
    k: int | None = None
    targets: list[str] | None = None
    factor: float | None = None
    weeks: float | None = None

    def as_dict(self) -> dict:
        return {k: v for k, v in self.model_dump().items() if v is not None}


class ScenarioRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"network": "us-banks-2022", "shocks": [{"type": "interest_rate_shock", "bp": 280}],
         "params": {"run_rate": 0.5, "run_trigger": 0.5}}]})
    network: str = Field(description="network id or file name (GET /api/v1/networks)")
    preset: str | int | None = Field(None, description="preset index or label substring; its shocks come first")
    shocks: list[ShockSpec] = Field(default_factory=list)
    params: dict[str, Any] = Field(default_factory=dict, description="engine parameter overrides (GET /api/v1/catalog/params)")
    intervention: Intervention | None = None


class MonteCarloConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    n_paths: int = Field(MC_DEFAULTS["n_paths"], ge=1, le=API_MAX_PATHS)
    seed: int = MC_DEFAULTS["seed"]
    mode: Literal["pd", "asset"] = MC_DEFAULTS["mode"]
    rho_global: float = Field(MC_DEFAULTS["rho_global"], ge=0, lt=1)
    rho_sector: float = Field(MC_DEFAULTS["rho_sector"], ge=0, lt=1)
    pd_default: float = Field(MC_DEFAULTS["pd_default"], gt=0, lt=1)
    asset_vol_default: float = Field(MC_DEFAULTS["asset_vol_default"], gt=0)
    systemic_threshold: float = Field(MC_DEFAULTS["systemic_threshold"], gt=0, le=1)


class MonteCarloRequest(ScenarioRequest):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"network": "synthetic-core_periphery", "config": {"n_paths": 1000, "seed": 7}}]})
    config: MonteCarloConfig = Field(default_factory=MonteCarloConfig)
    include_paths: bool = False


app = FastAPI(
    title="Financial contagion simulator API", version=__version__,
    description="Networks built from FDIC, BIS and SEC data; multi-channel contagion engine; Monte Carlo; "
                f"pre-registered research results. Model version {MODEL_VERSION}. Every result is reproducible "
                "from its request and the network file hash it reports.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


def _shocks(req: ScenarioRequest, ln) -> tuple[list[dict], dict]:
    shocks, params = [], {}
    if req.preset is not None:
        try:
            shocks, params = preset_request(ln, req.preset)
        except (KeyError, IndexError) as e:
            raise HTTPException(404, f"preset: {e}") from None
    shocks = shocks + [s.model_dump() for s in req.shocks]
    params.update(req.params)
    return shocks, params


@app.get("/api/v1", tags=["meta"])
def index() -> dict:
    return {"name": "financial-contagion-simulator", "package_version": __version__, "model_version": MODEL_VERSION,
            "docs": "/docs", "openapi": "/openapi.json",
            "endpoints": sorted({r.path for r in app.routes if getattr(r, "path", "").startswith("/api/v1")})}


@app.get("/api/v1/health", tags=["meta"])
def health() -> dict:
    return {"status": "ok", "networks": len(catalog().list()), "model_version": MODEL_VERSION}


@app.get("/api/v1/project", tags=["meta"])
def project() -> dict:
    p = ROOT / "project.json"
    if not p.exists():
        raise HTTPException(404, "project.json not found")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/v1/catalog/shocks", tags=["catalog"])
def shock_types() -> dict:
    return SHOCK_TYPES


@app.get("/api/v1/catalog/interventions", tags=["catalog"])
def intervention_types() -> dict:
    return INTERVENTIONS


@app.get("/api/v1/catalog/params", tags=["catalog"])
def param_catalog() -> dict:
    d = EngineParams().to_dict()
    return {k: {"default": v, "description": PARAM_DOCS.get(k, "")} for k, v in d.items()}


@app.get("/api/v1/networks", tags=["networks"])
def networks() -> list[dict]:
    return catalog().list()


@app.get("/api/v1/networks/{network}", tags=["networks"])
def network(network: str, full: bool = Query(False, description="return the whole exported payload")) -> dict:
    ln = _load(network)
    if full:
        return ln.payload
    p = ln.payload
    return {**ln.ref(), "description": p.get("description"), "currency": p.get("currency"), "summary": p["summary"],
            "params": p["params"], "presets": p.get("presets", []), "notes": p.get("notes", []),
            "provenance": p.get("provenance"), "schema": p["schema"]}


@app.get("/api/v1/networks/{network}/nodes", tags=["networks"])
def network_nodes(network: str) -> list[dict]:
    return [{k: n.get(k) for k in ("id", "name", "kind", "sector", "country", "attrs", "attr_sources")}
            for n in _load(network).payload["nodes"]]


@app.get("/api/v1/catalog/verification", tags=["catalog"])
def verification_levels() -> dict:
    return {"levels": VERIFICATION, "verified": list(VERIFIED_LEVELS)}


@app.get("/api/v1/networks/{network}/edges", tags=["networks"])
def network_edges(network: str, verification: str | None = Query(
        None, description="one level from /api/v1/catalog/verification, or 'verified' for every level that counts as "
                          "evidence of a real relationship")) -> list[dict]:
    p = _load(network).payload
    if verification and verification != "verified" and verification not in VERIFICATION:
        raise HTTPException(422, f"unknown verification level {verification!r}; known: verified, {', '.join(VERIFICATION)}")
    keep = set(VERIFIED_LEVELS) if verification == "verified" else {verification} if verification else None
    ids = [n["id"] for n in p["nodes"]]
    out = []
    for e in p["edges"]:
        if keep and e["ver"] not in keep:
            continue
        out.append({"source": ids[e["s"]], "target": ids[e["t"]], "type": e["type"], "verification": e["ver"],
                    **{k: e[k] for k in ("amount", "share_s", "share_t", "as_of", "attrs", "src") if k in e}})
    return out


@lru_cache(maxsize=32)
def _importance_cached(file: str, params_json: str) -> dict:
    return importance(catalog().load(file), json.loads(params_json))


@app.get("/api/v1/networks/{network}/importance", tags=["simulation"])
def network_importance(network: str) -> dict:
    ln = _load(network)
    return _importance_cached(ln.file, "{}")


@app.post("/api/v1/simulate", tags=["simulation"])
def run_scenario(req: ScenarioRequest) -> dict:
    ln = _load(req.network)
    shocks, params = _shocks(req, ln)
    if not shocks:
        raise HTTPException(422, "no shocks: give 'shocks' or 'preset'")
    try:
        return simulate(ln, shocks, params, req.intervention.as_dict() if req.intervention else None)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


@app.post("/api/v1/montecarlo", tags=["simulation"])
def run_montecarlo(req: MonteCarloRequest) -> dict:
    ln = _load(req.network)
    shocks, params = _shocks(req, ln)
    try:
        return monte_carlo(ln, req.config.model_dump(), params, shocks or None,
                           req.intervention.as_dict() if req.intervention else None, include_paths=req.include_paths)
    except ValueError as e:
        raise HTTPException(422, str(e)) from None


def _experiment_dir(experiment_id: str) -> Path:
    reg = json.loads((_results_dir() / "experiments.json").read_text(encoding="utf-8"))["experiments"]
    if experiment_id not in reg:
        raise HTTPException(404, f"unknown experiment {experiment_id}")
    return _results_dir() / experiment_id


@app.get("/api/v1/experiments", tags=["research"])
def experiments() -> dict:
    return json.loads((_results_dir() / "experiments.json").read_text(encoding="utf-8"))


@app.get("/api/v1/experiments/{experiment_id}", tags=["research"])
def experiment(experiment_id: str) -> dict:
    return json.loads((_experiment_dir(experiment_id) / "result.json").read_text(encoding="utf-8"))


@app.get("/api/v1/experiments/{experiment_id}/manifest", tags=["research"])
def experiment_manifest(experiment_id: str) -> dict:
    p = _experiment_dir(experiment_id) / "qros-run.json"
    if not p.exists():
        raise HTTPException(404, "no run manifest")
    return json.loads(p.read_text(encoding="utf-8"))


@app.get("/api/v1/experiments/{experiment_id}/tables", tags=["research"])
def experiment_tables(experiment_id: str) -> list[str]:
    return sorted(p.stem for p in _experiment_dir(experiment_id).glob("*.csv"))


@app.get("/api/v1/experiments/{experiment_id}/tables/{table}", tags=["research"], response_class=PlainTextResponse)
def experiment_table(experiment_id: str, table: str) -> PlainTextResponse:
    d = _experiment_dir(experiment_id)
    names = {p.stem: p for p in d.glob("*.csv")}
    name = table.removesuffix(".csv")
    if name not in names:  # only files that exist in the experiment folder; no path is built from the request
        raise HTTPException(404, f"unknown table {table}; available: {sorted(names)}")
    return PlainTextResponse(names[name].read_text(encoding="utf-8"), media_type="text/csv")
