# Schemas

JSON Schemas (draft 2020-12) are in `schemas/`; `tests/test_schemas.py` validates every shipped file and a computed
result of each kind against them.

| schema id | file(s) | JSON Schema |
|---|---|---|
| `fcsim.web-network/1` | `web/data/networks/*.json` | `schemas/network.schema.json` |
| `fcsim.scenario-result/1` | `fcsim simulate --out`, `POST /api/v1/simulate` | `schemas/scenario-result.schema.json` |
| `fcsim.montecarlo-result/1` | `fcsim montecarlo --out`, `POST /api/v1/montecarlo` | `schemas/montecarlo-result.schema.json` |
| `fcsim.importance-result/1` | `fcsim importance --out`, `GET …/importance` | `schemas/importance-result.schema.json` |
| `fcsim.experiment-result/1` | `results/<id>/result.json` | `schemas/experiment-result.schema.json` |
| `fcsim.experiment-index/1` | `results/experiments.json` | `schemas/experiment-index.schema.json` |
| `qros.run-manifest/1` | `results/<id>/qros-run.json` | defined by [quant-research-os](https://github.com/RasmusCodes/quant-research-os) |
| `rasmus-quant.project/1` | `project.json` | project metadata shared by the Rasmus quant projects |

## Network files (`fcsim.web-network/1`)

One file per network, written by `fcsim.networks.web_export.export`:

* `nodes[]`: `id`, `name`, `kind` (`bank`, `company`, `fund`, `government`, `asset_class`, …), `sector`,
  `country`, layout `x`/`y` in [0, 1], `attrs` (equity, total assets, liquid assets, runnable funding, revenue,
  margin, PD, rate sensitivity, floating debt, …) and `attr_sources` (where each attribute came from: XBRL
  concept and filing, FDIC field, or "hypothetical: …").
* `edges[]`: `s`, `t` (node indices), `type`, `ver` (evidence level, below), `amount`, `share_s`/`share_t`,
  `as_of`, `src` (filing URL, form, date and the quoted sentence).
* `engine`: the engine inputs in the order both engines use; matrices as sparse `[i, j, value]` triplets:

  | matrix | meaning | channel |
  |---|---|---|
  | `A[i,j]` | exposure of i to j (loans, bonds, receivables, undrawn commitments × drawn share) | credit |
  | `F[i,j]` | funding i receives from j | funding |
  | `S[i,j]` | share of i's inputs that come from j | supply |
  | `C[i,j]` | share of that input that cannot be replaced within the disruption window | supply |
  | `Dm[i,j]` | share of i's revenue that comes from j | demand |
  | `H[i,j]` | value of i's equity stake in j | equity |
  | `holdings[i,k]`, `depth[k]` | value of asset class k held by i; market depth of k | fire sale |

  Per node: `equity` (`null` = unknown or unlimited), `total_assets`, `liquid`, `revenue`, `margin`, `runnable`,
  `no_default` (cannot default endogenously), `immune` (can never be in default), `default_capacity` (share of
  output a defaulted company keeps producing), `inventory_weeks`.
* `params`: default `EngineParams` for the network; `presets[]`: labelled scenarios (`shocks`, `params`).
* `provenance`: dataset ids and hashes behind the network (see `data/manifest.json`).

### Evidence levels (`ver`)

| level | meaning | counts as verified |
|---|---|---|
| `filed_quantified` | counterparty named and amount or share stated in a regulatory filing | yes |
| `filed_named` | counterparty named in a filing; amount not stated | yes |
| `official_statistics` | official statistical or supervisory dataset (FDIC, BIS) | yes |
| `filed_anonymized` | amount stated for an unnamed counterparty ("Customer A"); the node is a placeholder | no |
| `company_release` | press release or investor material that is not an SEC filing | no |
| `press_reported` | reported by the press, not confirmed in a filing | no |
| `derived` | computed here (maximum-entropy reconstruction, allocation of a facility across lenders) | no |
| `hypothetical` | assumed for a scenario; not a claim about the world | no |

The terminal shows verified links only by default and labels every edge; the research reports results with and
without unverified links (experiment `FCS-I-industrial-missing-links`).

## Results

`fcsim.scenario-result/1`: the provenance envelope (see `docs/API.md`) plus

* `system`: `n_nodes` (defaultable), `n_defaults`, `initial_defaults` (forced at t = 0 by the scenario),
  `contagion_defaults` (all other defaults: insolvency or illiquidity found by the engine, **including** nodes
  that fail directly from an equity or price shock), `defaults_by_round`, `equity_loss` and `equity_loss_pct`
  (capped at each node's equity, over defaultable nodes), `defaulted_assets(_pct)`, `liquidity_shortfall`,
  `fire_sale_volume`, `min_price`, `rounds`, `loss_by_channel`.
* `nodes[]`: outcome per agent (`defaulted`, `default_round`, `cause`, equity before and lost, `capacity`,
  `activity`, `unmet_liquidity`, `fire_sold`); `asset_prices` after the cascade; `extra_capital` used by an
  intervention.

`fcsim.montecarlo-result/1`: `summary` with means and normal intervals (`mean ± 1.96 se`) for defaults,
cascade defaults and equity lost; Wilson 95% intervals for `p_any_contagion`, `p_systemic_event` and
`p_cascade_at_least` (≥ 1, 2, 5, 10 cascade defaults); `loss_q95`, `loss_q99`, `expected_shortfall_95`;
`contagion_multiplier` (all defaults / fundamental defaults). In Monte Carlo, *fundamental* means defaulted by the
draw (or forced by the scenario) and *contagion* every other default. `nodes[]`: `p_default`, `p_fundamental`.
`paths` (optional): every path's outcome.

`fcsim.importance-result/1`: for each node, the cascade after that node alone defaults —
`impact_mean_rel_loss` (average share of own equity the other nodes lose; the ranking used in the terminal),
`impact_equity_loss_pct` (equity-weighted), `impact_max_rel_loss`, `impact_defaults` and `vulnerability` (share of
own equity lost, averaged over every other node's default).

## Experiments

`results/<experiment_id>/result.json` (`fcsim.experiment-result/1`): `experiment_id`, `title`, `kind`
(the data class: `synthetic`, `historical-preregistered`, `historical-exploratory`, `descriptive`), `question`,
`preregistered`, `verdict`, `created_at_utc`, `model_version`, `package_version`, `code` (`commit` and `dirty`:
whether tracked files differed from that commit when it ran), `data` (dataset ids with sha256 and retrieval time),
`params`, `seed`, `tables` (CSV files next to it) and `result` (with `headline_metrics`). `qros-run.json` next to
it is the same run as a quant-research-os manifest.

`results/rts_experiments.json` is the experiment log for the RTS quant terminal, written by
`scripts/export_metadata.py` from the result files: one entry per tested hypothesis (A1-A3, B1, C1-C2, D1-D4, the
labelled exploratory variants, S1, S3), each with `metrics` in the terminal's vocabulary (`t_stat`, `p_value`, `auc`,
`ic`, `mae`, `n_obs`), a `result_kind` from its list (`statistical_study`, `forecast_evaluation`, `synthetic_demo`),
`oos`, `verdict`, `hypothesis`, `period`, `dataset`, the `experiment_id` and a `note` on how each number is defined
(for example: p-values are Holm-adjusted; a bootstrap p of zero is reported as the bound 1/n). Descriptive results
without a test statistic (S2, S4, the industrial networks) are in `docs/REPORT.md` only. `rts.yaml` sets
`experiments: "sdk_only"`, so the terminal uses this log instead of inferring results from the documents.
