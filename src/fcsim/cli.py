"""Command line: ``fcsim <command>`` (or ``python -m fcsim``).

  fcsim networks                                   list the exported networks
  fcsim presets us-banks-2022                      scenario presets of one network
  fcsim simulate us-banks-2022 --preset "rate rise + runs"
  fcsim simulate bis-banks --shock bank_failure:targets=US --param lgd=1.0 --csv nodes.csv
  fcsim montecarlo synthetic-core_periphery --paths 2000 --seed 7 --out mc.json
  fcsim importance industrial-ai_infra --top 10
  fcsim experiments [EXPERIMENT_ID]                registry of research results and their verdicts
  fcsim serve --port 8000                          HTTP API (needs the [api] extra)

Shock syntax: ``TYPE[:key=value[:key=value...]]`` with targets comma-separated, e.g.
``interest_rate_shock:bp=280`` or ``supplier_disruption:targets=TSM:severity=0.5``; a JSON object also works.
Every JSON or CSV written carries the run id, UTC time, model version and the network file's sha256.
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import os
import sys
from pathlib import Path
from typing import Any

from ._version import MODEL_VERSION, __version__
from .data.provenance import ROOT, write_text_lf
from .simulate.shocks import INTERVENTIONS, SHOCK_TYPES

NUMERIC_SHOCK_KEYS = {"severity", "bp"}


def results_dir() -> Path:
    return Path(os.environ.get("FCSIM_RESULTS_DIR") or ROOT / "results")


# ----------------------------------------------------------------------------- argument parsing helpers
def _value(v: str) -> Any:
    low = v.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        return v


def parse_shock(spec: str) -> dict:
    spec = spec.strip()
    if spec.startswith("{"):
        return json.loads(spec)
    head, *rest = spec.split(":")
    out: dict[str, Any] = {"type": head}
    for kv in rest:
        if "=" not in kv:
            raise argparse.ArgumentTypeError(f"bad shock field {kv!r} (expected key=value)")
        k, v = kv.split("=", 1)
        if k == "targets":
            out["targets"] = [t for t in v.split(",") if t]
        elif k in NUMERIC_SHOCK_KEYS:
            out[k] = float(v)
        else:
            out[k] = v
    return out


def parse_params(items: list[str] | None) -> dict:
    out: dict[str, Any] = {}
    for it in items or []:
        if "=" not in it:
            raise argparse.ArgumentTypeError(f"bad parameter {it!r} (expected key=value)")
        k, v = it.split("=", 1)
        out[k] = [c for c in v.split(",") if c] if k == "channels" else _value(v)
    return out


def parse_intervention(spec: str | None) -> dict | None:
    if not spec:
        return None
    if spec.strip().startswith("{"):
        return json.loads(spec)
    head, *rest = spec.split(":")
    out: dict[str, Any] = {"kind": head}
    for kv in rest:
        k, v = kv.split("=", 1)
        out[k] = [t for t in v.split(",") if t] if k == "targets" else _value(v)
    return out


# ----------------------------------------------------------------------------- output helpers
def _pct(x: float | None, d: int = 1) -> str:
    return "-" if x is None else f"{x * 100:.{d}f}%"


def _money(x: float | None) -> str:
    if x is None:
        return "-"
    a = abs(x)
    return f"${x / 1e6:,.2f}tn" if a >= 1e6 else f"${x / 1e3:,.1f}bn" if a >= 1e3 else f"${x:,.1f}m"


def _write_json(path: str, obj: dict) -> None:
    write_text_lf(path, json.dumps(obj, indent=1) + "\n")
    print(f"wrote {path}", file=sys.stderr)


def _write_csv(path: str, rows: list[dict], meta: dict) -> None:
    """Rows plus provenance columns (run id, time, model version, network hash) on every line."""
    if not rows:
        return
    buf = io.StringIO()
    cols = list(meta) + [k for k in rows[0] if k not in meta]
    w = csv.DictWriter(buf, fieldnames=cols, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({**meta, **{k: ("" if v is None else v) for k, v in r.items()}})
    write_text_lf(path, buf.getvalue())
    print(f"wrote {path}", file=sys.stderr)


def _csv_meta(res: dict) -> dict:
    return {"run_id": res["run_id"], "created_at_utc": res["created_at_utc"], "model_version": res["model_version"],
            "network": res["network"]["id"], "network_sha256": res["network"]["sha256"]}


# ----------------------------------------------------------------------------- commands
def cmd_networks(a, cat) -> int:
    nets = cat.list()
    if a.json:
        print(json.dumps(nets, indent=1))
        return 0
    print(f"{'id':<28} {'group':<11} {'nodes':>5} {'edges':>6}  basis")
    for e in nets:
        print(f"{e['id']:<28} {e['group']:<11} {e['nodes']:>5} {e['edges']:>6}  {e['basis']}")
    return 0


def cmd_presets(a, cat) -> int:
    ln = cat.load(a.network)
    for k, p in enumerate(ln.payload.get("presets") or []):
        print(f"[{k}] {p['label']}\n    shocks: {json.dumps(p['shocks'])}  params: {json.dumps(p.get('params') or {})}")
    return 0


def _scenario_request(a, ln) -> tuple[list[dict], dict]:
    from .networks.payload import preset_request
    shocks, params = [], {}
    if a.preset is not None:
        shocks, params = preset_request(ln, a.preset)
    shocks = shocks + [parse_shock(s) for s in a.shock or []]
    params.update(parse_params(a.param))
    return shocks, params


def cmd_simulate(a, cat) -> int:
    from .networks.payload import simulate
    ln = cat.load(a.network)
    shocks, params = _scenario_request(a, ln)
    if not shocks:
        print("no shock given: use --preset or --shock (fcsim presets NETWORK lists the presets)", file=sys.stderr)
        return 2
    res = simulate(ln, shocks, params, parse_intervention(a.intervention))
    if a.out:
        _write_json(a.out, res)
    if a.csv:
        _write_csv(a.csv, res["nodes"], _csv_meta(res))
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    s = res["system"]
    print(f"{ln.payload['title']}  [{res['run_id']}, {res['model_version']}]")
    print(f"defaults {s['n_defaults']} ({s['initial_defaults']} forced at t = 0 + {s['contagion_defaults']} in the cascade) | "
          f"equity lost {_pct(s['equity_loss_pct'])} ({_money(s['equity_loss'])}) | rounds {s['rounds']}")
    print(f"liquidity shortfall {_money(s['liquidity_shortfall'])} | fire sales {_money(s['fire_sale_volume'])} | "
          f"defaulted assets {_pct(s['defaulted_assets_pct'])}")
    if res.get("extra_capital"):
        print(f"intervention capital {_money(res['extra_capital'])}")
    hit = sorted((n for n in res["nodes"] if n["equity_lost"]), key=lambda n: -(n["equity_lost_pct"] or 0))[: a.top]
    if hit:
        print(f"\n{'node':<34} {'outcome':<16} {'equity lost':>12} {'share':>7}")
        for n in hit:
            out = f"default r{n['default_round']}" if n["defaulted"] else "survived"
            print(f"{n['name'][:34]:<34} {out:<16} {_money(n['equity_lost']):>12} {_pct(n['equity_lost_pct']):>7}")
    return 0


def cmd_montecarlo(a, cat) -> int:
    from .networks.payload import monte_carlo
    ln = cat.load(a.network)
    shocks, params = _scenario_request(a, ln)
    cfg = {k: v for k, v in {"n_paths": a.paths, "seed": a.seed, "mode": a.mode, "rho_global": a.rho_global,
                             "rho_sector": a.rho_sector, "pd_default": a.pd_default,
                             "systemic_threshold": a.systemic_threshold}.items() if v is not None}
    res = monte_carlo(ln, cfg, params, shocks or None, parse_intervention(a.intervention), include_paths=bool(a.paths_csv))
    if a.out:
        _write_json(a.out, {k: v for k, v in res.items() if k != "paths"} if not a.paths_csv else res)
    if a.paths_csv:
        P = res["paths"]
        rows = [{"path": i, **{k: P[k][i] for k in P}} for i in range(len(P["n_defaults"]))]
        _write_csv(a.paths_csv, rows, _csv_meta(res))
    if a.json:
        print(json.dumps({k: v for k, v in res.items() if k != "paths"}, indent=1))
        return 0
    s = res["summary"]
    c = res["request"]["config"]
    print(f"{ln.payload['title']}  [{res['run_id']}, {res['model_version']}]  {s['n_paths']} paths, seed {c['seed']}, mode {c['mode']}")
    print(f"P(any contagion) {_pct(s['p_any_contagion']['p'])} (95% CI {_pct(s['p_any_contagion']['ci'][0])}-{_pct(s['p_any_contagion']['ci'][1])})")
    print(f"P(equity lost >= {_pct(c['systemic_threshold'], 0)}) {_pct(s['p_systemic_event']['p'])} "
          f"(95% CI {_pct(s['p_systemic_event']['ci'][0])}-{_pct(s['p_systemic_event']['ci'][1])})")
    m = s["mean_equity_loss_pct"]
    print(f"mean equity lost {_pct(m['mean'], 2)} ± {_pct(1.96 * m['se'], 2)} | 99th pct {_pct(s['loss_q99'])} | "
          f"ES95 {_pct(s['expected_shortfall_95'])} | contagion multiplier {s['contagion_multiplier']:.2f}")
    top = sorted(res["nodes"], key=lambda n: -n["p_default"])[: a.top]
    print(f"\n{'node':<34} {'P(default)':>10} {'fundamental':>12}")
    for n in top:
        print(f"{n['name'][:34]:<34} {_pct(n['p_default']):>10} {_pct(n['p_fundamental']):>12}")
    return 0


def cmd_importance(a, cat) -> int:
    from .networks.payload import importance
    ln = cat.load(a.network)
    res = importance(ln, parse_params(a.param))
    if a.out:
        _write_json(a.out, res)
    if a.csv:
        _write_csv(a.csv, res["nodes"], _csv_meta(res))
    if a.json:
        print(json.dumps(res, indent=1))
        return 0
    print(f"{ln.payload['title']}  [{res['run_id']}]  impact = mean share of equity others lose when the node defaults")
    print(f"{'node':<34} {'impact':>8} {'max hit':>8} {'defaults':>8} {'vulnerability':>13}")
    for r in res["nodes"][: a.top]:
        if r["impact_mean_rel_loss"] is None:
            continue
        print(f"{r['name'][:34]:<34} {_pct(r['impact_mean_rel_loss'], 2):>8} {_pct(r['impact_max_rel_loss']):>8} "
              f"{int(r['impact_defaults']):>8} {_pct(r['vulnerability'], 2):>13}")
    return 0


def cmd_experiments(a, _cat) -> int:
    reg = json.loads((results_dir() / "experiments.json").read_text(encoding="utf-8"))
    if a.experiment:
        p = results_dir() / a.experiment / "result.json"
        if not p.exists():
            print(f"unknown experiment {a.experiment}; known: {', '.join(reg['experiments'])}", file=sys.stderr)
            return 2
        d = json.loads(p.read_text(encoding="utf-8"))
        print(json.dumps(d if a.json else {k: d[k] for k in d if k not in ("result", "tables")}, indent=1))
        return 0
    if a.json:
        print(json.dumps(reg, indent=1))
        return 0
    for eid, e in reg["experiments"].items():
        print(f"{eid:<40} {e['kind']:<26} {e['verdict']}")
    return 0


def cmd_serve(a, _cat) -> int:
    try:
        import uvicorn
    except ImportError:
        print("the API needs the api extra: pip install -e .[api]", file=sys.stderr)
        return 2
    if a.data_dir:
        os.environ["FCSIM_DATA_DIR"] = str(a.data_dir)
    uvicorn.run("fcsim.api.app:app", host=a.host, port=a.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="fcsim", description="Financial contagion simulator",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--version", action="version", version=f"fcsim {__version__} ({MODEL_VERSION})")
    ap.add_argument("--data-dir", help="directory with index.json and networks/ (default: web/data or $FCSIM_DATA_DIR)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("networks", help="list networks")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_networks)

    p = sub.add_parser("presets", help="scenario presets of a network")
    p.add_argument("network")
    p.set_defaults(fn=cmd_presets)

    def scenario_args(p):
        p.add_argument("network")
        p.add_argument("--preset", help="preset index or label substring")
        p.add_argument("--shock", action="append", help=f"shock spec; types: {', '.join(SHOCK_TYPES)}")
        p.add_argument("--param", action="append", help="engine parameter key=value (e.g. lgd=0.4, channels=credit,funding)")
        p.add_argument("--intervention", help=f"kind[:key=value...]; kinds: {', '.join(INTERVENTIONS)}")
        p.add_argument("--out", help="write the full result as JSON")
        p.add_argument("--json", action="store_true", help="print JSON instead of a summary")
        p.add_argument("--top", type=int, default=12)

    p = sub.add_parser("simulate", help="run one deterministic scenario")
    scenario_args(p)
    p.add_argument("--csv", help="write the per-node table as CSV")
    p.set_defaults(fn=cmd_simulate)

    p = sub.add_parser("montecarlo", help="correlated defaults + cascades over many paths")
    scenario_args(p)
    p.add_argument("--paths", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--mode", choices=["pd", "asset"])
    p.add_argument("--rho-global", type=float)
    p.add_argument("--rho-sector", type=float)
    p.add_argument("--pd-default", type=float)
    p.add_argument("--systemic-threshold", type=float)
    p.add_argument("--paths-csv", help="write every path's outcome as CSV")
    p.set_defaults(fn=cmd_montecarlo)

    p = sub.add_parser("importance", help="systemic importance of every node")
    p.add_argument("network")
    p.add_argument("--param", action="append")
    p.add_argument("--out")
    p.add_argument("--csv")
    p.add_argument("--json", action="store_true")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(fn=cmd_importance)

    p = sub.add_parser("experiments", help="research results registry")
    p.add_argument("experiment", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_experiments)

    p = sub.add_parser("serve", help="run the HTTP API")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    cat = None
    if a.cmd not in ("experiments", "serve"):
        from .networks.payload import Catalog
        cat = Catalog(a.data_dir)
    try:
        return a.fn(a, cat)
    except (KeyError, ValueError, argparse.ArgumentTypeError) as e:
        print(f"error: {e.args[0] if e.args else e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
