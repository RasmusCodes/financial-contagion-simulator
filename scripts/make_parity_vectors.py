"""Reference values for the JavaScript port (web/test/vectors.json): the browser engine must reproduce them.

Covers the random-number generator, the inverse normal, the engine on every exported network (each preset,
two single-node defaults, one combined shock), interventions, systemic importance, the Monte Carlo inputs built
from each network, and portable Monte Carlo runs with their summary statistics.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from fcsim.data.provenance import ROOT, utc_now, write_text_lf  # noqa: E402
from fcsim.networks.payload import (inputs_from_payload, mc_meta_from_payload, network_from_payload,  # noqa: E402
                                    params_from_payload, resolve_shocks)
from fcsim.rng import Xoshiro128  # noqa: E402
from fcsim.simulate import ShockState, apply_intervention, run_engine, systemic_importance  # noqa: E402
from fcsim.simulate.portable import ppnd16, run_monte_carlo_portable, summarize_portable  # noqa: E402
from fcsim.simulate.shocks import Shock, apply_shocks  # noqa: E402

WEB = ROOT / "web"


def result_dict(inp, res, st) -> dict:
    fin = np.isfinite(inp.equity)
    return {"defaulted": res.defaulted.astype(int).tolist(), "default_round": res.default_round.tolist(),
            "cause": res.cause, "equity": [float(v) if f else None for v, f in zip(res.equity, fin)],
            "capacity": res.capacity.tolist(), "activity": res.activity.tolist(), "prices": res.prices.tolist(),
            "unmet": res.unmet_liquidity.tolist(), "rounds": int(res.rounds),
            "system": {k: v for k, v in res.system(inp, st).items() if k != "loss_by_channel"}}


def mc_vector(file: str, inp, prm, cfg: dict, meta: dict) -> dict:
    mc = run_monte_carlo_portable(inp, prm, cfg, meta)
    return {"file": file, "cfg": cfg, "meta": meta, **mc, "summary": summarize_portable(mc, cfg.get("systemic_threshold", 0.1))}


def main() -> None:
    vec = {"generated_at_utc": utc_now(), "rng": {}, "ppnd16": [], "engine": [], "mc": [], "si": [], "mc_meta": {}}
    for seed in (1, 42, 20261127):
        r = Xoshiro128(seed)
        u = [r.next_u32() for _ in range(8)]
        r2 = Xoshiro128(seed)
        z = [r2.normal() for _ in range(6)]
        vec["rng"][str(seed)] = {"u32": u, "normal": z}
    for p in (1e-10, 1e-3, 0.02, 0.3, 0.5, 0.7, 0.975, 0.999, 1 - 1e-10):
        vec["ppnd16"].append([p, ppnd16(p)])
    files = json.loads((WEB / "data" / "index.json").read_text())["networks"]
    for f in files:
        p = json.loads((WEB / "data" / "networks" / f["file"]).read_text())
        inp = inputs_from_payload(p)
        net = network_from_payload(p)
        rng = np.random.default_rng(len(f["file"]))
        cases = [(pr["label"], resolve_shocks(p, pr["shocks"]), pr.get("params", {})) for pr in p.get("presets", [])]
        defaultable = [i for i in range(inp.n) if not inp.no_default[i]]
        for i in rng.choice(defaultable, size=min(2, len(defaultable)), replace=False):
            cases.append((f"default {inp.ids[i]}", [{"type": "bank_failure", "targets": [inp.ids[i]]}], {}))
        cases.append(("combined", [{"type": "liquidity_shock", "severity": 0.3},
                                   {"type": "bank_failure", "targets": [inp.ids[defaultable[0]]]}],
                      {"run_rate": 0.3, "run_trigger": 0.3}))
        for label, shocks, extra in cases:
            prm = params_from_payload(p, extra)
            st = apply_shocks(net, inp, [Shock(**{k: v for k, v in s.items()}) for s in shocks], prm)
            res = run_engine(inp, st, prm, record_history=False)
            vec["engine"].append({"file": f["file"], "label": label, "shocks": shocks, "params": extra,
                                  "result": result_dict(inp, res, st)})
        for kind, kw in (("capital_uniform", {"amount": 0.5}), ("exposure_cap", {"cap": 0.25}), ("compression", {})):
            inp2 = apply_intervention(inp, kind, **kw)
            st = ShockState.empty(inp.n, inp.holdings.shape[1])
            st.initial_default[defaultable[0]] = True
            prm = params_from_payload(p)
            res = run_engine(inp2, st, prm, record_history=False)
            vec["engine"].append({"file": f["file"], "label": f"intervention {kind}", "intervention": [kind, kw],
                                  "shocks": [{"type": "bank_failure", "targets": [inp.ids[defaultable[0]]]}],
                                  "params": {}, "result": result_dict(inp2, res, st)})
        if inp.n <= 50:
            si = systemic_importance(inp, params_from_payload(p))
            vec["si"].append({"file": f["file"], **{k: [None if not np.isfinite(x) else float(x) for x in v]
                                                     for k, v in si.items()}})
        meta = mc_meta_from_payload(p)
        vec["mc_meta"][f["file"]] = meta
        if f["file"].startswith("synthetic"):
            cfg = {"n_paths": 60, "seed": 7, "mode": "pd", "rho_global": 0.15, "rho_sector": 0.1, "pd_default": 0.03,
                   "asset_vol_default": 0.1, "systemic_threshold": 0.1}
            vec["mc"].append(mc_vector(f["file"], inp, params_from_payload(p), cfg, meta))
            vec["mc"].append(mc_vector(f["file"], inp, params_from_payload(p), dict(cfg, mode="asset", seed=11), meta))
        elif f["file"] in ("us-banks-2022.json", "industrial-semis.json"):
            cfg = {"n_paths": 30, "seed": 20261127, "mode": "pd", "rho_global": 0.15, "rho_sector": 0.1,
                   "pd_default": 0.05, "asset_vol_default": 0.08, "systemic_threshold": 0.05}
            vec["mc"].append(mc_vector(f["file"], inp, params_from_payload(p), cfg, meta))
    from fcsim import mathlab
    vec["math"] = {"examples": mathlab.examples(), "reference": mathlab.reference()}
    write_text_lf(WEB / "test" / "vectors.json", json.dumps(vec))
    print("engine cases", len(vec["engine"]), "mc runs", len(vec["mc"]), "si", len(vec["si"]), "mc inputs", len(vec["mc_meta"]))


if __name__ == "__main__":
    main()
