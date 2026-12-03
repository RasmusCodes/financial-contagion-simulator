# Interfaces: Python, command line, HTTP

All three run the same code (`fcsim.networks.payload`) on the same network files the browser terminal loads
(`web/data/networks/*.json`), so a scenario gives the same numbers everywhere. The JavaScript port is checked
against Python on every network (`web/test/parity.mjs`; `tests/test_parity_vectors.py` checks the other direction).

Every computed result carries:

| field | meaning |
|---|---|
| `schema` | `fcsim.scenario-result/1`, `fcsim.montecarlo-result/1` or `fcsim.importance-result/1` (JSON Schemas in `schemas/`) |
| `run_id` | `scenario-…`, `montecarlo-…`, `importance-…`: a hash of the request, the network file's sha256 and the model version. Same id, same numbers. |
| `created_at_utc` | when it was computed |
| `model_version`, `package_version` | `fcsim-engine-1.0`, `1.0.0`; the model version changes whenever outputs for the same inputs change |
| `result_type` | `simulation`: a model output on the stated network, never an observation |
| `network` | id, file, **sha256 of the network file**, as-of date, when the file was generated |
| `request` | the shocks, parameter overrides, intervention and Monte Carlo settings exactly as received |

Money is in millions of the network's currency (USD for every network shipped); shares are fractions.

## Python

```python
from fcsim.networks.payload import Catalog, simulate, monte_carlo, importance

cat = Catalog()                                   # web/data, or $FCSIM_DATA_DIR
ln = cat.load("us-banks-2022")                    # id or file name
r = simulate(ln, [{"type": "interest_rate_shock", "bp": 280}], params={"run_rate": 0.5, "run_trigger": 0.5})
r["system"]["n_defaults"], r["system"]["equity_loss_pct"]          # 3, 0.404

mc = monte_carlo(cat.load("synthetic-core_periphery"), {"n_paths": 2000, "seed": 7})
mc["summary"]["p_any_contagion"]                  # {"p": ..., "ci": [lo, hi]} (Wilson 95%)

si = importance(cat.load("bis-banks"))            # every node's default, one at a time
```

Lower level: `fcsim.simulate` (`EngineInputs`, `run_engine`, `apply_shocks`, `apply_intervention`,
`run_monte_carlo`, `systemic_importance`) and the models in `fcsim.models`, `fcsim.graph`, `fcsim.markov`,
`fcsim.percolation`, `fcsim.credit`, `fcsim.reconstruct` (derivations in `docs/math/`).

## Command line

```
fcsim networks                                    # id, group, nodes, edges, evidence basis
fcsim presets us-banks-2022                       # scenario presets with their shocks and parameters
fcsim simulate us-banks-2022 --preset "runs"      # preset by index or label substring
fcsim simulate bis-banks --shock bank_failure:targets=US --param lgd=1.0 --out r.json --csv nodes.csv
fcsim simulate industrial-semis --shock supplier_disruption:targets=TSM:severity=0.5 \
      --intervention dual_sourcing:targets=TSM:factor=0.5
fcsim montecarlo synthetic-core_periphery --paths 2000 --seed 7 --mode pd --out mc.json --paths-csv paths.csv
fcsim importance industrial-ai_infra --top 10 --csv importance.csv
fcsim experiments                                 # registry: id, kind, verdict
fcsim experiments FCS-B-us-banks-2008 [--json]    # one experiment's envelope (or the full result)
fcsim serve --port 8000                           # HTTP API
```

* Shock: `TYPE[:key=value[:key=value…]]`, targets comma-separated, or a JSON object. Types:
  `bank_failure`, `corporate_bankruptcy`, `supplier_disruption`, `liquidity_shock`, `interest_rate_shock`
  (`bp`), `commodity_shock` (`commodity`, `severity`), `semiconductor_shortage`, `credit_market_freeze`.
* Parameters: `--param key=value` for any `EngineParams` field (`lgd`, `horizon_years`, `run_rate`,
  `run_trigger`, `depth_scale`, `technology`, `channels=credit,funding`, …).
* Interventions: `capital_uniform:amount=0.25`, `capital_targeted:amount=0.25:k=5` (ranked by systemic impact),
  `exposure_cap:cap=0.25`, `compression`, `liquidity_backstop:amount=1`, `dual_sourcing:targets=…:factor=0.5`,
  `inventory_buffer:weeks=4`, `deposit_guarantee`.
* CSV files carry `run_id`, `created_at_utc`, `model_version`, `network`, `network_sha256` on every row.
* Exit code 2 on invalid input (unknown network, shock type, target node or parameter), with the reason on stderr.

## HTTP API

`fcsim serve` (or `uvicorn fcsim.api.app:app`) starts a FastAPI app; interactive docs at `/docs`, the schema at
`/openapi.json` (also committed as `docs/openapi.json`). Nothing a request does is stored. CORS is open for GET
and POST so a local dashboard can call it; it has no authentication, so do not expose it publicly as is.

| method | path | returns |
|---|---|---|
| GET | `/api/v1` | name, versions, list of endpoints |
| GET | `/api/v1/health` | status, number of networks, model version |
| GET | `/api/v1/project` | `project.json` (rasmus-quant.project/1) |
| GET | `/api/v1/catalog/shocks` | shock types and what they do |
| GET | `/api/v1/catalog/interventions` | interventions and what they do |
| GET | `/api/v1/catalog/params` | engine parameters: default and meaning |
| GET | `/api/v1/catalog/verification` | evidence levels of relationships, and which count as verified |
| GET | `/api/v1/networks` | the catalog (`web/data/index.json`) |
| GET | `/api/v1/networks/{id}` | metadata, sha256, presets, notes, provenance; `?full=true` for the whole file |
| GET | `/api/v1/networks/{id}/nodes` | nodes with attributes and their sources |
| GET | `/api/v1/networks/{id}/edges` | edges with evidence; `?verification=verified` or one level |
| GET | `/api/v1/networks/{id}/importance` | `fcsim.importance-result/1` (cached per network) |
| POST | `/api/v1/simulate` | `fcsim.scenario-result/1` |
| POST | `/api/v1/montecarlo` | `fcsim.montecarlo-result/1` (at most 5,000 paths per request) |
| GET | `/api/v1/experiments` | `results/experiments.json` |
| GET | `/api/v1/experiments/{id}` | `results/{id}/result.json` |
| GET | `/api/v1/experiments/{id}/manifest` | the qros run manifest |
| GET | `/api/v1/experiments/{id}/tables` | names of the CSV tables |
| GET | `/api/v1/experiments/{id}/tables/{name}` | one CSV table (only files that exist in that experiment's folder) |

```bash
curl -s localhost:8000/api/v1/simulate -H 'content-type: application/json' -d '{
  "network": "us-banks-2022",
  "shocks": [{"type": "interest_rate_shock", "bp": 280}],
  "params": {"run_rate": 0.5, "run_trigger": 0.5}
}'

curl -s localhost:8000/api/v1/montecarlo -H 'content-type: application/json' -d '{
  "network": "synthetic-core_periphery",
  "config": {"n_paths": 2000, "seed": 7, "mode": "pd", "rho_global": 0.15, "rho_sector": 0.1},
  "intervention": {"kind": "capital_uniform", "amount": 0.25}
}'
```

Errors: 404 for an unknown network, preset or experiment; 422 for an invalid body (unknown shock type, target
node, parameter or Monte Carlo setting), with the reason in `detail`.

## Monte Carlo settings

| key | default | meaning |
|---|---|---|
| `n_paths` | 1000 | paths (API limit 5,000; library limit 20,000) |
| `seed` | 20261127 | xoshiro128** seed; the browser uses the same generator, so the same seed gives the same paths |
| `mode` | `pd` | `pd`: node defaults when its latent factor falls below Φ⁻¹(PD); `asset`: its assets move by vol × factor |
| `rho_global`, `rho_sector` | 0.15, 0.10 | factor loadings: X = √ρg Zg + √ρs Z(sector) + √(1−ρg−ρs) ε |
| `pd_default` | 0.02 | PD for nodes without one in the data |
| `asset_vol_default` | 0.08 | asset volatility for `asset` mode when not in the data |
| `systemic_threshold` | 0.10 | share of system equity lost that counts as a systemic event |
