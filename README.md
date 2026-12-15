# Financial Contagion Simulator

A systemic-risk laboratory: how defaults, liquidity shortages, fire sales and supply disruptions spread through
banks, lenders and supply chains. The mathematics is written from scratch and checked against production
libraries, the networks are built from FDIC, BIS and SEC data with every link labelled by its evidence, and the
claims about the real world are tested with pre-registered studies, including the ones that failed.

**Live terminal:** https://rasmuscodes.github.io/apps/contagion-simulator/ (runs entirely in the browser) ·
**Write-up:** https://rasmuscodes.github.io/projects/contagion-simulator/

## What is inside

* **Network mathematics** (`fcsim.graph`, `fcsim.markov`, `fcsim.percolation`): strongly connected components and
  bow-tie structure, strongest exposure paths, eigenvector / Katz / PageRank / HITS / betweenness / closeness;
  absorbing Markov chains (fundamental matrix, absorption probabilities and times), matrix exponential and logarithm,
  rating-migration generators; Newman-Ziff percolation, generating functions and the Gai-Kapadia contagion window.
* **Contagion models** (`fcsim.models`): Eisenberg-Noe clearing (three solvers) and Rogers-Veraart default costs,
  Furfine / Gai-Kapadia threshold cascades, DebtRank, Greenwood-Landier-Thesmar fire sales, Elliott-Golub-Jackson
  cross-holdings, Leontief / Ghosh production networks with inventories, an infectious-default Markov chain.
* **Credit and reconstruction** (`fcsim.credit`, `fcsim.reconstruct`): Merton, Vasicek, factor copulas; maximum
  entropy, minimum density and fitness-ensemble reconstruction of networks known only through totals.
* **Simulation engine** (`fcsim.simulate`): six channels (credit, funding, supply, demand, equity, fire sale), eight
  shock types (bank failure, corporate bankruptcy, supplier disruption, liquidity, interest rate, commodity,
  semiconductor shortage, credit freeze), eight interventions, Monte Carlo with correlated defaults and common
  random numbers. The same engine runs in the browser (`web/js/engine.js`), checked number for number against
  Python on every network.
* **Networks**: US banks (2022, FDIC call reports), cross-border bank claims (BIS, 2026-Q2), six industrial
  networks from SEC filings (semiconductors, AI infrastructure, data centers and power, aerospace, industrial
  equipment, energy; 374 relationships, each citing its filing with the quoted sentence or XBRL fact) and
  synthetic networks.
* **Research** (`docs/REPORT.md`): which nodes are systemically important, whether centrality predicts contagion,
  how structure matters, which interventions work, how much missing links change the answers.
* **Interfaces**: the browser terminal, a command line (`fcsim`), an HTTP API (FastAPI) and the Python package.

## Results at a glance

| | finding | type |
|---|---|---|
| Centrality | The simplest measure (how much others are exposed to a node) predicts the damage of its default better than Katz, DebtRank, eigenvector, PageRank, betweenness or a learned combination (rank correlation 0.63 / 0.59 out of sample). | synthetic |
| 2023 bank run | Fire-sale vulnerability, portfolio overlap and interbank DebtRank add nothing to the balance sheet in explaining 2023Q1 deposit outflows (t = -0.19, -0.39, 0.30). | pre-registered, not supported |
| 2008-11 failures | Fire-sale vulnerability raises out-of-sample AUC from 0.892 to 0.938, but 0.044 of the 0.046 gain comes from a non-network term with the same form. | pre-registered, supported |
| Supplier contagion | Suppliers lose about 1% around a major customer's bankruptcy filing, but they lost as much a year earlier. | pre-registered, not supported |
| Missing links | Maximum-entropy reconstruction understates cascades in 86 of 86 quarters of true BIS data, minimum density overstates them in 86 of 86; rankings survive (median Spearman 0.99). | pre-registered, supported (D1, D2, D4) |
| Structure | Same balance sheets and shocks: P(any contagion) from 0.4% (complete network) to 63% (ring). | synthetic |
| Interventions | With equal capital budgets, targeting the "most systemic" banks beats uniform buffers only for some structures; exposure caps remove almost all contagion. | synthetic |

Several pre-registered predictions were wrong (run fragility vs uninsured deposits, B1, C1, C2, D3); they are
reported in the same detail as the rest.

## Quick start

```bash
git clone https://github.com/RasmusCodes/financial-contagion-simulator
cd financial-contagion-simulator
python -m venv .venv && . .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev,research,api]"
pytest                                               # 230 tests
node web/test/parity.mjs                             # browser engine vs Python reference values
```

Command line (every network ships in `web/data/`, so nothing needs downloading):

```bash
fcsim networks
fcsim simulate us-banks-2022 --preset "runs"
fcsim simulate bis-banks --shock bank_failure:targets=US --param lgd=1.0 --csv nodes.csv
fcsim montecarlo synthetic-core_periphery --paths 2000 --seed 7
fcsim importance industrial-ai_infra --top 10
fcsim experiments
```

HTTP API: `fcsim serve --port 8000`, then http://127.0.0.1:8000/docs. The terminal locally:
`python -m http.server 8870 --directory web` and open http://127.0.0.1:8870/. Details: `docs/API.md`.

## Learning material

Each algorithm comes with intuition, a step-by-step derivation, the assumptions it needs, where it breaks, a
known-answer example and the test that checks the implementation against a library or a closed form:

1. `docs/math/01-graphs-and-centrality.md`
2. `docs/math/02-markov-chains.md`
3. `docs/math/03-percolation.md`
4. `docs/math/04-clearing-and-cascades.md`
5. `docs/math/05-debtrank-and-fire-sales.md`
6. `docs/math/06-production-networks.md`
7. `docs/math/07-default-models-and-monte-carlo.md`
8. `docs/math/08-network-reconstruction.md`

The terminal's *Math lab* tab shows the intermediate steps interactively, one card per algorithm family:
centrality iterates, Tarjan's search step by step and Brandes' dependencies, Eisenberg-Noe and Rogers-Veraart
clearing, DebtRank rounds, Greenwood-Landier-Thesmar fire sales round by round, Elliott-Golub-Jackson
cross-holdings, percolation and the contagion window, input-output multipliers, absorbing chains, the matrix
logarithm behind the annualised rating matrix, infectious defaults (exact chain, simulation, mean field), Merton's
Newton steps, the Vasicek one-factor model and network reconstruction (RAS, minimum density, fitness). The example
inputs come from `fcsim.mathlab`; `node web/test/parity.mjs` checks the browser's numbers against the package's.

## Repository layout

```
src/fcsim/            package: graph, markov, percolation, models, credit, reconstruct, simulate, networks,
                      research, data (downloaders + provenance), api, cli
web/                  static terminal (vanilla ES modules, no build); web/data = exported networks and results
scripts/              data extraction, network builds, experiment runners, exports, reproduce.py
results/<id>/         result.json + CSV tables + qros-run.json per experiment; experiments.json registry
data/                 manifest.json (provenance of every file), curated relationships, processed public data
docs/                 REPORT, EXPERIMENTS, PREREGISTRATION, DATA, API, SCHEMAS, math/
schemas/              JSON Schemas for every output
project.json, rts.yaml   machine-readable project metadata (Rasmus quant platform, RTS terminal)
```

## Data, licences and what is not in the repository

Public data (FDIC, BIS, SEC, U.S. Treasury, ECB) is fetched by script and its derived tables are committed;
`data/manifest.json` records the source, URL, retrieval time and sha256 of every file. Licensed WRDS data
(Compustat, CRSP, FactSet Revere) is **not** in the repository: only aggregate statistics computed from it are
published. Raw downloads and caches are git-ignored. Every relationship and attribute says whether it is filed,
official, derived or hypothetical (`docs/DATA.md`, `docs/SCHEMAS.md`). No API keys or credentials are stored
anywhere: SEC requests read a contact string from the `SEC_USER_AGENT` environment variable at run time.

## Provenance and machine-readable outputs

* Every result records its schema, run or experiment id, UTC time, model version (`fcsim-engine-1.0`), code
  commit and the hashes of the data it used. Scenario, Monte Carlo and importance results carry a run id that is a
  hash of the request and the network file, so equal ids mean equal numbers.
* JSON Schemas for networks, results and the experiment registry are in `schemas/` and validated in the tests.
* `results/<id>/qros-run.json` lets [quant-research-os](https://github.com/RasmusCodes/quant-research-os) ingest
  every run; `project.json` (`rasmus-quant.project/1`), `rts.yaml` and `results/rts_experiments.json` describe the
  project to the Rasmus quant platform and the RTS terminal; `docs/openapi.json` is the API schema.
* `python scripts/reproduce.py` re-runs the experiments and compares them with the stored results.

## What works and what does not

Works: everything listed above; 230 tests (known answers, comparisons with networkx / SciPy / statsmodels /
scikit-learn, reductions of the engine to the classical models, schema validation, CLI and API); Python and
browser engines agree on every exported network.

Limits:

* The engine is a stylised composition of classical models, not a calibrated forecast; its parameters are
  stated, labelled where assumed, and adjustable.
* The industrial networks contain only disclosed relationships (13% of the supplier-customer links FactSet Revere
  lists among the same companies); private companies' equity is unknown, so they never default endogenously.
* Bilateral exposures between US banks are not public; that layer is a reconstruction.
* Rebuilding the networks needs the downloads; Study C and the Revere coverage check need WRDS access.
* No trading strategy is proposed or claimed.

## Licence

MIT (`LICENSE`). Data remains under its providers' terms (`docs/DATA.md`).
