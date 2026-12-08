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

DATA_CLASS = {"synthetic": "synthetic", "historical-preregistered": "historical", "historical-exploratory": "historical",
              "descriptive": "historical"}

# The RTS quant terminal reads results/rts_experiments.json with its own vocabulary (quant-terminal rtshf/extract/common.py
# METRIC_KEYS and the experiments.result_kind column): only these metric names are kept, one value of each per entry, and an
# entry needs at least one of them besides n_obs / corr / beta / volatility. One entry per tested hypothesis therefore.
RTS_METRICS = {"sharpe", "sortino", "calmar", "alpha", "t_stat", "p_value", "ic", "ir", "hit_rate", "cagr", "ann_return",
               "total_return", "max_drawdown", "volatility", "turnover", "beta", "r2", "mae", "rmse", "mape", "brier",
               "log_loss", "auc", "accuracy", "pnl", "corr", "n_obs"}
RTS_RESULT_KINDS = {"historical_backtest", "simulation", "statistical_study", "forecast_evaluation", "live", "paper",
                    "synthetic_demo"}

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
             '"results/rts_experiments.json", "project.json"]',
             "# The experiment list is results/rts_experiments.json; results the terminal would infer from prose are not used.",
             'experiments: "sdk_only"']
    return "\n".join(lines) + "\n"


def _result(eid: str) -> dict:
    return json.loads((ROOT / "results" / eid / "result.json").read_text(encoding="utf-8"))


def _p_bound(p: float, n_boot: int) -> float:
    """A bootstrap p of 0 means no draw went the other way: report the bound 1/n instead of an exact zero."""
    return max(float(p), 1.0 / n_boot)


def _entry(res: dict, name: str, kind: str, metrics: dict, *, oos: bool, verdict: str, hypothesis: str, period: str,
           dataset: str, note: str = "") -> dict:
    bad = set(metrics) - RTS_METRICS
    if bad:
        raise ValueError(f"{name}: metrics outside the RTS vocabulary: {sorted(bad)}")
    if kind not in RTS_RESULT_KINDS:
        raise ValueError(f"{name}: result_kind {kind!r} is not one of the RTS kinds")
    return {"name": name, "metrics": {k: float(v) for k, v in metrics.items()}, "logged": res["created_at_utc"],
            "oos": oos, "costs": None, "result_kind": kind, "period": period, "hypothesis": hypothesis, "verdict": verdict,
            "dataset": dataset, "experiment_id": res["experiment_id"], "data_class": res["kind"],
            "preregistered": res["preregistered"], "model_version": res["model_version"], "note": note}


def rts_experiments() -> list[dict]:
    """One entry per tested hypothesis, in the RTS terminal's vocabulary, every value read from results/<id>/result.json.

    Descriptive results without a test statistic (S2, S4, the industrial networks) are in docs/REPORT.md only."""
    out = []
    sup = lambda t: "supported" if t else "not supported"  # noqa: E731

    a = _result("FCS-A-us-banks-2023")
    feat = {"N1_glt_iv": "fire-sale indirect vulnerability (GLT)", "N2_overlap_centrality": "portfolio-overlap centrality",
            "N3_interbank_debtrank": "interbank DebtRank on the reconstructed network"}
    for h, t in sorted(a["result"]["main"]["tests"].items()):
        out.append(_entry(a, f"FCS-A {h}: {feat[t['feature']]} adds to the balance sheet in explaining 2023Q1 deposit outflows",
                          "statistical_study", {"t_stat": t["t"], "p_value": t["p_holm"], "n_obs": a["result"]["main"]["n"]},
                          oos=False, verdict=sup(t["supported"]),
                          hypothesis=f"{h}: negative coefficient on {feat[t['feature']]} in OLS of deposit growth on the "
                                     "standardised balance sheet plus the measure (HC3), Holm-corrected over A1-A3",
                          period="features 2022-12-31, outcome deposit growth 2022Q4 to 2023Q1",
                          dataset="FDIC call reports: insured banks with assets of at least $1bn",
                          note="p_value is Holm-adjusted and one-sided"))

    b = _result("FCS-B-us-banks-2008")
    r = b["result"]
    per = "train: 2007Q4 features and 2008-09 failures; test: 2009Q4 features and 2010-11 failures"
    ds = "FDIC call reports and failed-bank list: insured banks with assets of at least $100m"
    out.append(_entry(b, "FCS-B B1: fire-sale vulnerability improves the prediction of 2010-11 bank failures",
                      "forecast_evaluation", {"auc": r["B1"]["auc_new"], "p_value": _p_bound(r["B1"]["p_one_sided_le0"], r["B1"]["n_boot"]),
                                              "n_obs": r["n_test"]},
                      oos=True, verdict=sup(r["B1"]["supported"]),
                      hypothesis="B1: test-sample AUC of balance sheet + GLT indirect vulnerability exceeds the balance sheet alone",
                      period=per, dataset=ds,
                      note=f"auc is the test AUC with the network term (balance sheet alone {r['B1']['auc_base']:.3f}); "
                           f"p_value is a bound: no paired bootstrap draw of {r['B1']['n_boot']} reversed the sign"))
    ex = r["exploratory"]
    for key, label in (("direct_vs_baseline", "own loss / equity alone, no network term"),
                       ("N1_beyond_direct", "network spillover beyond own loss / equity")):
        x = ex[key]
        out.append(_entry(b, f"FCS-B exploratory: {label}", "forecast_evaluation",
                          {"auc": x["auc_new"], "p_value": _p_bound(x["p_one_sided_le0"], x["n_boot"]), "n_obs": ex["n_test"]},
                          oos=True, verdict=f"exploratory: AUC +{x['diff']:.3f} (95% CI {x['lo']:.3f} to {x['hi']:.3f})",
                          hypothesis="exploratory, added after the outcome data (docs/PREREGISTRATION.md, change 2)",
                          period=per, dataset=ds, note="p_value is a bound from the paired bootstrap"))

    c = _result("FCS-C-supplier-contagion")
    m = c["result"]["main"]
    per = "customer 8-K Item 1.03 filings 2004-08-23 to 2024-11-29"
    ds = "SEC EDGAR full-text search; Compustat customer segments and CRSP daily returns via WRDS (aggregates only)"
    car, plc = m["car_m1_p1"], c["result"]["placebo"]["car_m1_p1"]
    out.append(_entry(c, "FCS-C C1: suppliers' 3-day abnormal return around a major customer's bankruptcy filing is negative",
                      "statistical_study", {"t_stat": car["t"], "p_value": m["C1"]["p_holm"], "n_obs": m["n_pairs"]},
                      oos=False, verdict=sup(m["C1"]["supported"]),
                      hypothesis="C1: mean market-adjusted CAR[-1, +1] < 0, errors clustered by event, Holm over C1-C2",
                      period=per, dataset=ds,
                      note=f"mean CAR {car['mean'] * 100:.2f}% over {m['n_events']} filings; the same pairs a year earlier "
                           f"{plc['mean'] * 100:.2f}% (t {plc['t']:.2f}); p_value is Holm-adjusted and one-sided"))
    s = m["C2_slope"]
    out.append(_entry(c, "FCS-C C2: the supplier's return falls with the customer's share of its sales", "statistical_study",
                      {"t_stat": s["t"], "p_value": m["C2"]["p_holm"], "n_obs": s["n"]},
                      oos=False, verdict=sup(m["C2"]["supported"]),
                      hypothesis="C2: negative slope of CAR[-1, +1] on dependence (sales to the customer / supplier sales)",
                      period=per, dataset=ds, note="p_value is Holm-adjusted and one-sided"))

    for eid, tag in (("FCS-D-bis-reconstruction", ""), ("FCS-D-bis-reconstruction-real-capital", " (exploratory, reported capital)")):
        d = _result(eid)
        sm = d["result"]["summary"]
        per = f"{sm['first']} to {sm['last']} ({sm['n_quarters']} quarters)"
        ds = "BIS consolidated banking statistics: claims among reporting banking systems"
        expl = bool(tag)
        verdict = (lambda ok: ("exploratory: " if expl else "") + ("supported" if ok else "not supported"))
        for h, label, key in (("D1", "maximum entropy understates the cascade after one system fails", "D1_ME_underestimates"),
                              ("D2", "minimum density overstates it", "D2_MD_overestimates")):
            x = sm[key]
            out.append(_entry(d, f"FCS-D {h}{tag}: {label}", "statistical_study",
                              {"p_value": x["sign_test"]["p"], "n_obs": x["sign_test"]["n_nonzero"]},
                              oos=False, verdict=verdict(x["supported"]),
                              hypothesis=f"{h}: sign of the difference in mean defaults per single trigger, reconstruction "
                                         "minus true network, across quarters (sign test, ties dropped)",
                              period=per, dataset=ds,
                              note=f"{x['sign_test']['k']} of {x['sign_test']['n_nonzero']} quarters with a difference; mean "
                                   f"{x['block_bootstrap']['mean']:+.3f} defaults (block-bootstrap 95% CI "
                                   f"{x['block_bootstrap']['lo']:+.3f} to {x['block_bootstrap']['hi']:+.3f})"))
        x = sm["D3_FE_beats_ME"]
        out.append(_entry(d, f"FCS-D D3{tag}: the fitness ensemble has a lower DebtRank error than maximum entropy",
                          "statistical_study", {"p_value": x["block_bootstrap"]["p_ge0"], "n_obs": sm["n_quarters"]},
                          oos=False, verdict=verdict(x["supported"]),
                          hypothesis="D3: mean absolute DebtRank error, fitness ensemble minus maximum entropy, below zero "
                                     "(block bootstrap over years)",
                          period=per, dataset=ds,
                          note=f"difference {x['block_bootstrap']['mean']:+.4f}; the ensemble was better in "
                               f"{x['share_quarters_FE_better'] * 100:.0f}% of quarters; p_value = share of bootstrap draws >= 0"))
        x = sm["D4_ME_ranking"]
        out.append(_entry(d, f"FCS-D D4{tag}: the maximum-entropy DebtRank ranking stays close to the true one",
                          "statistical_study", {"ic": x["median_spearman"], "n_obs": sm["n_quarters"]},
                          oos=False, verdict=verdict(x["supported"]),
                          hypothesis="D4: Spearman correlation of reconstructed and true DebtRank >= 0.8 in at least 80% of quarters",
                          period=per, dataset=ds,
                          note=f"ic = median rank correlation across quarters; >= 0.8 in {x['share_spearman_ge_0.8'] * 100:.0f}% "
                               f"of quarters; mean top-5 overlap {x['mean_top5_overlap'] * 100:.0f}%"))

    s1 = _result("FCS-S1-gai-kapadia-window")
    rows = [r for r in s1["result"]["rows"] if r["p_global_analytic"] > 0]
    gaps = [abs(r["p_global_analytic"] - r["p_global_mc"]) for r in rows]
    out.append(_entry(s1, "FCS-S1: Gai-Kapadia generating-function result vs simulation inside the contagion window",
                      "synthetic_demo", {"mae": sum(gaps) / len(gaps), "n_obs": len(rows)},
                      oos=False, verdict=s1["verdict"],
                      hypothesis="probability of a global cascade after one default: analytic vs 300 simulations per mean degree",
                      period="synthetic", dataset="synthetic directed random networks, 1,000 banks",
                      note=f"mae over the {len(rows)} mean degrees inside the window; largest gap {max(gaps):.3f} at its edge"))

    s3 = _result("FCS-S3-centrality-predicts-contagion")
    for regime, g in sorted(s3["result"]["regimes"].items()):
        perf = g["performance"]
        best = max(perf, key=lambda k: perf[k]["mean_spearman"])
        for measure, label in (("in_strength", "in-strength (how much others are exposed to the node)"),
                               ("learned_combination", "learned combination of all measures")):
            x = perf[measure]
            others = sorted((k for k in perf if k != measure), key=lambda k: -perf[k]["mean_spearman"])
            out.append(_entry(s3, f"FCS-S3 ({regime} regime, capital {g['capital_ratio'] * 100:.0f}%): {label} ranks "
                                  "the damage each default causes", "synthetic_demo",
                              {"ic": x["mean_spearman"], "n_obs": x["n_networks"]},
                              oos=True, verdict=("best of the 9 measures" if measure == best else
                                                 f"below {best.replace('_', '-')} ({perf[best]['mean_spearman']:.2f})"),
                              hypothesis="rank correlation between a centrality measure and the losses a node's default "
                                         "causes; combination fitted on 200 training networks, scored on 200 new ones",
                              period="synthetic", dataset="synthetic random networks, 60 banks",
                              note=f"ic = mean Spearman over test networks (se {x['se']:.3f}); next best: "
                                   + ", ".join(f"{k} {perf[k]['mean_spearman']:.2f}" for k in others[:3])))
    return out


def main() -> None:
    p = project_json()
    write_text_lf(ROOT / "project.json", json.dumps(p, indent=2) + "\n")
    write_text_lf(ROOT / "rts.yaml", rts_yaml(p))
    log = rts_experiments()
    write_text_lf(ROOT / "results" / "rts_experiments.json", json.dumps(log, indent=1) + "\n")
    print(f"results/rts_experiments.json: {len(log)} entries")
    try:
        from fcsim.api.app import app
        write_text_lf(ROOT / "docs" / "openapi.json", json.dumps(app.openapi(), indent=1) + "\n")
    except ImportError:
        print("fastapi not installed: docs/openapi.json not refreshed")
    print(f"project.json ({len(p['companies'])} companies, {len(p['experiments'])} experiments), rts.yaml, "
          "results/rts_experiments.json, docs/openapi.json")


if __name__ == "__main__":
    main()
