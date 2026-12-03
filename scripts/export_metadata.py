"""Machine-readable metadata for the Rasmus quant platform: project.json (rasmus-quant.project/1), rts.yaml (RTS quant
terminal manifest), results/rts_experiments.json (RTS terminal experiment log) and docs/openapi.json (HTTP API).

Everything is derived from the code and the stored results, so rerunning after any change keeps them in sync.
    python scripts/export_metadata.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcsim._version import MODEL_VERSION, __version__  # noqa: E402
from fcsim.data.provenance import ROOT, write_text_lf  # noqa: E402

REPO = "https://github.com/RasmusCodes/financial-contagion-simulator"
SITE = "https://rasmuscodes.github.io"
TITLE = "Financial Contagion Simulator"
SUMMARY = ("Systemic-risk laboratory: graph algorithms, absorbing Markov chains, percolation, Eisenberg-Noe clearing, "
           "DebtRank, fire sales, production networks and credit models written from scratch and checked against "
           "networkx/SciPy; a six-channel contagion engine (credit, funding, supply, demand, equity, fire sales) with "
           "eight shock types and Monte Carlo; bank networks from FDIC and BIS data and industrial supply-chain "
           "networks from SEC filings; four pre-registered tests on real data.")

# Per-experiment annotations for the RTS experiment log (what the result files do not say on their own).
ANNOT = {
    "FCS-A-us-banks-2023": {"period": "2022Q4 features -> 2023Q1 deposit growth", "oos": False, "hypothesis": "A1-A3",
                            "dataset": "FDIC call reports (963 banks >= $1bn)"},
    "FCS-B-us-banks-2008": {"period": "train 2007Q4 -> 2008-09 failures; test 2009Q4 -> 2010-11 failures", "oos": True,
                            "hypothesis": "B1", "dataset": "FDIC call reports and failures"},
    "FCS-C-supplier-contagion": {"period": "8-K Item 1.03 filings 2004-2024", "oos": False, "hypothesis": "C1, C2",
                                 "dataset": "SEC EDGAR full-text search; Compustat segments and CRSP (WRDS, aggregates only)"},
    "FCS-D-bis-reconstruction": {"period": "2005-Q1 to 2026-Q2", "oos": False, "hypothesis": "D1-D4",
                                 "dataset": "BIS consolidated banking statistics"},
    "FCS-D-bis-reconstruction-real-capital": {"period": "2013 onwards", "oos": False, "dataset": "BIS consolidated banking statistics"},
    "FCS-I-industrial-systemic": {"oos": False, "dataset": "SEC filings (curated relationships)"},
    "FCS-I-industrial-missing-links": {"oos": False, "dataset": "SEC filings; FactSet Revere via WRDS (counts only)"},
    "FCS-S1-gai-kapadia-window": {"oos": False, "dataset": "synthetic"},
    "FCS-S2-network-structure": {"oos": False, "dataset": "synthetic"},
    "FCS-S3-centrality-predicts-contagion": {"oos": True, "dataset": "synthetic (200 training / 200 test networks)"},
    "FCS-S4-interventions": {"oos": False, "dataset": "synthetic"},
}
DATA_CLASS = {"synthetic": "synthetic", "historical-preregistered": "historical", "historical-exploratory": "historical",
              "descriptive": "historical"}

MODELS = [
    {"name": "Strongly connected components (iterative Tarjan), bow-tie decomposition", "module": "fcsim.graph.algorithms", "checked_against": "networkx"},
    {"name": "Dijkstra strongest exposure paths, walk/Neumann decomposition of exposures", "module": "fcsim.graph.algorithms", "checked_against": "networkx; Neumann series on a DAG"},
    {"name": "Eigenvector, Katz, PageRank, HITS, Brandes betweenness, closeness, clustering, assortativity", "module": "fcsim.graph.centrality", "checked_against": "networkx"},
    {"name": "Absorbing Markov chains (fundamental matrix, absorption probabilities, times and variance), Pade expm, inverse scaling-and-squaring log, Denman-Beavers sqrt, generator regularisation", "module": "fcsim.markov", "checked_against": "scipy.linalg; gambler's ruin closed form; simulation"},
    {"name": "Newman-Ziff percolation, generating functions, Molloy-Reed, Gai-Kapadia contagion window", "module": "fcsim.percolation", "checked_against": "theory and Monte Carlo; networkx"},
    {"name": "Eisenberg-Noe clearing (Picard, fictitious default, LP) and Rogers-Veraart default costs", "module": "fcsim.models.eisenberg_noe", "checked_against": "known answers; the three solvers agree; scipy.optimize.linprog (HiGHS)"},
    {"name": "Furfine / Gai-Kapadia threshold cascades", "module": "fcsim.models.threshold", "checked_against": "known answers; engine reduction"},
    {"name": "DebtRank (original, differential, linear)", "module": "fcsim.models.debtrank", "checked_against": "known values; closed form of the linear version"},
    {"name": "Greenwood-Landier-Thesmar fire sales (aggregate vulnerability, systemicness, indirect vulnerability)", "module": "fcsim.models.firesales", "checked_against": "single-bank closed form; systemicness sums to AV"},
    {"name": "Elliott-Golub-Jackson cross-holdings", "module": "fcsim.models.crossholdings", "checked_against": "dependency-matrix identities"},
    {"name": "Leontief / Ghosh input-output and supply cascades with inventories", "module": "fcsim.models.production", "checked_against": "textbook example; engine reduction"},
    {"name": "Infectious-default continuous-time Markov chain (exact 2^n, Gillespie, mean field)", "module": "fcsim.models.infectious", "checked_against": "exact vs Gillespie"},
    {"name": "Merton structural model, Vasicek large-pool, Gaussian and t factor copulas, credit triangle", "module": "fcsim.credit", "checked_against": "scipy root finding; simulation"},
    {"name": "Network reconstruction (maximum entropy RAS, minimum density, fitness ensemble)", "module": "fcsim.reconstruct", "checked_against": "marginal constraints; BIS bilateral data (Study D)"},
    {"name": "Six-channel contagion engine and eight shock types", "module": "fcsim.simulate.engine", "checked_against": "reductions to the threshold cascade and the supply cascade; JavaScript port (web/test/parity.mjs)"},
    {"name": "Monte Carlo with common random numbers, Wilson intervals, bootstrap", "module": "fcsim.simulate.montecarlo", "checked_against": "identical fundamental draws across arms; Wilson boundary cases; xoshiro128** reference stream shared with the browser"},
    {"name": "OLS (HC3, clustered), logit, AUC, Holm", "module": "fcsim.research.stats", "checked_against": "statsmodels; scikit-learn"},
]

DATA_SOURCES = [
    {"name": "FDIC BankFind Suite API (call reports, failures)", "licence": "public-domain", "timing": "quarter end; filed about 30 days later"},
    {"name": "BIS consolidated banking statistics (SDMX API)", "licence": "BIS terms: free reuse with attribution", "timing": "quarter end"},
    {"name": "SEC EDGAR filings, XBRL company facts, full-text search", "licence": "public-domain", "timing": "filing date"},
    {"name": "U.S. Treasury daily par yield curve", "licence": "public-domain"},
    {"name": "ECB euro reference rates", "licence": "ECB reuse policy (attribution)"},
    {"name": "S&P Global Ratings Form NRSRO Exhibit 1 transition tables (public SEC filing)", "licence": "public filing; parsed tables"},
    {"name": "WRDS: Compustat customer segments, CRSP daily returns, FactSet Revere", "licence": "licensed; never redistributed, aggregates only"},
]


def companies() -> list[str]:
    out = set()
    for f in sorted((ROOT / "web" / "data" / "networks").glob("industrial-*.json")):
        p = json.loads(f.read_text(encoding="utf-8"))
        for n in p["nodes"]:
            if n["kind"] == "company" and re.fullmatch(r"[A-Z]{1,5}", n["id"]):
                out.add(n["id"])
    return sorted(out)


def experiments() -> list[dict]:
    reg = json.loads((ROOT / "results" / "experiments.json").read_text(encoding="utf-8"))["experiments"]
    return [{"id": k, "kind": v["kind"], "data_class": DATA_CLASS.get(v["kind"], v["kind"]), "preregistered": v["preregistered"],
             "verdict": v["verdict"], "path": v["path"]} for k, v in sorted(reg.items())]


def project_json() -> dict:
    return {
        "schema": "rasmus-quant.project/1", "name": "financial-contagion-simulator", "title": TITLE, "version": __version__,
        "model_version": MODEL_VERSION, "description": SUMMARY, "repository": REPO,
        "homepage": f"{SITE}/projects/contagion-simulator/", "demo": f"{SITE}/apps/contagion-simulator/",
        "license": "MIT", "language": "python", "python": ">=3.11",
        "categories": ["research_tools", "equity_research", "alt_data"],
        "companies": companies(),
        "entry_points": {
            "cli": "fcsim (networks, presets, simulate, montecarlo, importance, experiments, serve)",
            "python": ["fcsim.networks.payload", "fcsim.simulate", "fcsim.models", "fcsim.graph", "fcsim.markov",
                       "fcsim.percolation", "fcsim.credit", "fcsim.reconstruct", "fcsim.research"],
            "rest": "fcsim serve -> FastAPI app fcsim.api.app:app (docs/API.md, docs/openapi.json)",
            "web": "web/index.html (static; JavaScript port of the engine in web/js/engine.js)",
        },
        "models": MODELS,
        "data_sources": DATA_SOURCES,
        "outputs": [
            {"path": "web/data/networks/*.json", "schema": "schemas/network.schema.json"},
            {"path": "fcsim simulate / POST /api/v1/simulate", "schema": "schemas/scenario-result.schema.json"},
            {"path": "fcsim montecarlo / POST /api/v1/montecarlo", "schema": "schemas/montecarlo-result.schema.json"},
            {"path": "fcsim importance / GET /api/v1/networks/{id}/importance", "schema": "schemas/importance-result.schema.json"},
            {"path": "results/<experiment_id>/result.json", "schema": "schemas/experiment-result.schema.json"},
            {"path": "results/<experiment_id>/qros-run.json", "schema": "qros.run-manifest/1"},
            {"path": "results/experiments.json", "schema": "schemas/experiment-index.schema.json"},
            {"path": "results/rts_experiments.json", "schema": "RTS quant terminal SDK"},
            {"path": "data/manifest.json", "schema": "dataset id -> source, URL, retrieval time, sha256, licence"},
        ],
        "experiments": experiments(),
        "data_classes": {
            "synthetic": "simulated networks with known data-generating processes (seeded)",
            "historical": "real data; pre-registered tests are marked preregistered = true",
            "backtest": "none: no trading strategy is claimed",
            "live": "none",
        },
        "integrations": {
            "quant-research-os": "qros ingest results/<experiment_id>/qros-run.json",
            "rts-quant-terminal": "rts.yaml and results/rts_experiments.json",
        },
        "reproduce": [
            "pip install -e .[dev,data,research,api]",
            "python scripts/export_web.py              # networks (needs data/ downloads for real networks)",
            "python scripts/run_synthetic.py           # S1-S4",
            "python scripts/run_industrial_research.py # industrial networks",
            "python scripts/export_research_web.py && python scripts/make_parity_vectors.py",
            "pytest && node web/test/parity.mjs",
        ],
    }


def rts_yaml(p: dict) -> str:
    lines = ["# RTS quant terminal manifest (optional). Generated by scripts/export_metadata.py; see quant-terminal/sdk/rts_sdk.py.",
             f"name: {json.dumps(TITLE)}", 'category: "research_tools"', f"summary: {json.dumps(SUMMARY)}",
             f"companies: [{', '.join(json.dumps(c) for c in p['companies'])}]",
             "data_sources: [" + ", ".join(json.dumps(d["name"]) for d in DATA_SOURCES) + "]",
             'outputs: ["web/data/networks/*.json", "results/experiments.json", "results/*/result.json", '
             '"results/rts_experiments.json", "project.json"]']
    return "\n".join(lines) + "\n"


def rts_experiments() -> list[dict]:
    out = []
    reg = json.loads((ROOT / "results" / "experiments.json").read_text(encoding="utf-8"))["experiments"]
    for eid, v in sorted(reg.items()):
        d = json.loads((ROOT / v["path"]).read_text(encoding="utf-8"))
        hm = d["result"].get("headline_metrics") or {}
        a = ANNOT.get(eid, {})
        pv = {k: x for k, x in hm.items() if "p_holm" in k or k.startswith("p_")}
        out.append({"name": f"{eid}: {d['title']}", "metrics": {k: x for k, x in hm.items() if isinstance(x, (int, float))},
                    "logged": d["created_at_utc"], "oos": a.get("oos"), "costs": None,
                    "result_kind": DATA_CLASS.get(d["kind"], d["kind"]), "period": a.get("period"),
                    "hypothesis": a.get("hypothesis"), "verdict": d["verdict"], "dataset": a.get("dataset"),
                    "p_values": pv or None, "preregistered": d["preregistered"], "experiment_id": eid,
                    "model_version": d["model_version"]})
    return out


def main() -> None:
    p = project_json()
    write_text_lf(ROOT / "project.json", json.dumps(p, indent=2) + "\n")
    write_text_lf(ROOT / "rts.yaml", rts_yaml(p))
    write_text_lf(ROOT / "results" / "rts_experiments.json", json.dumps(rts_experiments(), indent=1) + "\n")
    try:
        from fcsim.api.app import app
        write_text_lf(ROOT / "docs" / "openapi.json", json.dumps(app.openapi(), indent=1) + "\n")
    except ImportError:
        print("fastapi not installed: docs/openapi.json not refreshed")
    print(f"project.json ({len(p['companies'])} companies, {len(p['experiments'])} experiments), rts.yaml, "
          "results/rts_experiments.json, docs/openapi.json")


if __name__ == "__main__":
    main()
