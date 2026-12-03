# Research report

Five questions, answered with the experiments in `results/` (registry: `results/experiments.json`; how each was
run: `docs/EXPERIMENTS.md`). Every number below is read from a result file and can be recomputed with the command
listed there. Labels:

* **pre-registered**: real data, hypotheses and tests fixed in `docs/PREREGISTRATION.md` and committed
  (85cd1ec, 2026-11-28) before any outcome data was downloaded;
* **exploratory**: real data, analysis added after seeing outcomes (labelled where it appears);
* **descriptive**: model output on networks built from real data, not a test of a prediction;
* **synthetic**: simulated networks with known data-generating processes;
* **simulation**: a single scenario run on a network file (the terminal, `fcsim simulate`).

Nothing here is a trading result and no edge is claimed.

## Summary

| question | answer | evidence |
|---|---|---|
| 1. Who is systemically important? | In bank networks, the largest node by far (US banking system in the BIS network; JPMorgan in the US network). In industrial networks, large buyers with concentrated commitments (OpenAI, Meta, hyperscalers) and unnamed major customers, but the losses they cause are small (≤ 1.1% of others' equity on average) because filings disclose few large exposures. Rankings are stable across undisclosed parameters (Kendall τ 0.94-0.99). | descriptive, simulation |
| 2. Does centrality predict contagion? | In simulations the simplest measure wins: how much others are exposed to a node (in-strength, rank correlation 0.63 / 0.59 out of sample) beats Katz, DebtRank, eigenvector, PageRank, betweenness and a learned combination. In real bank data, network measures added nothing to the 2023 deposit outflows beyond the balance sheet (A1-A3 not supported) and very little to 2010-11 failures beyond a direct-loss term (B1 supported, but 0.044 of its 0.046 AUC gain comes from a non-network term). | synthetic; pre-registered A, B |
| 3. How does structure matter? | With identical balance sheets and shocks, the probability of any contagion ranges from 0.4% (complete network) to 63% (ring); core-periphery networks are the most resilient sparse structure. Contagion happens in a window of connectivity (mean degree 1.5-7); near its upper edge cascades are rare but total. | synthetic |
| 4. Which interventions work? | Exposure caps remove almost all contagion but constrain lending. With an equal capital budget, uniform buffers are a reliable default; targeting beats them only for some structure × measure pairs (eigenvector targeting on scale-free networks: -12.0 vs -7.1 defaults; any targeting on core-periphery). In the 2022 US bank network, deposit guarantees remove the fire sales but not the defaults, because the failing banks are insolvent on marked assets. | synthetic; simulation |
| 5. How sensitive to missing links? | Levels are biased in a known direction: on the true BIS network, maximum-entropy reconstruction understates cascades in 86 of 86 quarters and minimum density overstates them in 86 of 86. Rankings survive maximum entropy (median Spearman 0.99) but not dropping a whole evidence class from sparse industrial networks (τ 0.25-1.0, median 0.71). Filings capture 13% of FactSet Revere's current links among the same companies. | pre-registered D; descriptive |

Pre-registered predictions that turned out wrong: M1 run fragility did not beat the uninsured share (A); B1 was
predicted to fail and passed; C1 and C2 were predicted to pass and failed; the fitness ensemble was predicted to
beat maximum entropy (D3) and was worse in every quarter. They are reported in full below.

---

## 1. Who is systemically important?

**Method.** For each node, default it alone and run the cascade; impact = the average share of their own equity
that the other defaultable nodes lose (each node weighted equally, so a few very large balance sheets do not
dominate the ranking); also reported: the equity-weighted loss, the largest single loss and the number of further
defaults (`fcsim importance`, `GET /api/v1/networks/{id}/importance`).

**Banks (simulation on official statistics).** BIS cross-border claims, 2026-Q2, LGD 0.6, credit channel only:
the US banking system's default costs the other systems 9.4% of their equity on average and pushes one into
default; then France 5.6%, United Kingdom 4.5%, Germany 4.0%, Canada 1.8%. Most vulnerable to the others'
failures: India (6.9% of its equity on average), the United Kingdom (3.2%) and Switzerland (2.7%). In the 2022 US network,
JPMorgan's default costs the other 39 banks 6.7% of their equity on average (48% for the most exposed) without
further defaults; the next is Bank of America at 1.1%. The US interbank layer is a maximum-entropy reconstruction
(labelled derived), so these bank-level numbers depend on question 5.

**Industrial networks (descriptive, `FCS-I-industrial-systemic`).** Base parameters; rank stability = mean
Kendall τ between the base ranking and the rankings under a 24-point grid of undisclosed parameters (loss given
default 40-80%, 3-6 months of lost revenue, default input share 5-15%, criticality 0.3-0.7).

| network | nodes | links | most important (mean equity loss of the others) | rank stability τ (min) |
|---|---|---|---|---|
| AI infrastructure | 83 | 135 | OpenAI 1.13%, Meta 0.84%, IREN 0.81% | 0.95 (0.87) |
| Data centers and power | 55 | 93 | Meta 0.89%, Fluidstack 0.87%, IREN 0.77% | 0.94 (0.84) |
| Semiconductors | 71 | 84 | Qualcomm's unnamed customers A 0.63% and B 0.58%, Apple 0.50% | 0.98 (0.95) |
| Energy | 39 | 49 | JPMorgan 0.53%, Bloom Energy's unnamed customer A 0.33%, Enphase's customer A 0.18% | 0.96 (0.93) |
| Aerospace | 38 | 63 | FTAI Aviation's unnamed customers A 0.39% and B 0.30%, Airbus 0.20% | 0.98 (0.95) |
| Industrial equipment | 25 | 28 | Bank of America 0.28%, PACCAR 0.26%, Daimler Truck 0.15% | 0.99 (0.97) |

The important nodes are buyers whose commitments make up a large share of a supplier's revenue (OpenAI's
compute contracts with CoreWeave, $18.4bn, and Amazon; Meta's with CoreWeave, $14.2bn, and Nebius) and lenders
named in many credit agreements (JPMorgan, Bank of America). The magnitudes are small because the networks contain only disclosed
relationships (question 5); they are a floor on interconnection, not an estimate of it.

## 2. Does centrality predict contagion?

**Synthetic (`FCS-S3`).** 200 random networks to fit a combination, 200 new networks to test; target = the losses
a node's default causes others; metric = mean rank correlation across test networks (standard error ≈ 0.01).

| measure | robust regime (capital 8%) | fragile regime (capital 3%) |
|---|---|---|
| in-strength (how much others are exposed to the node) | **0.63** | **0.59** |
| Katz | 0.59 | 0.57 |
| DebtRank | 0.58 | 0.53 |
| learned combination (fitted on the training networks) | 0.55 | 0.57 |
| eigenvector | 0.50 | 0.51 |
| size | 0.46 | 0.31 |
| out-strength | 0.45 | 0.29 |
| betweenness | 0.42 | 0.41 |
| PageRank | 0.41 | 0.30 |

Sophisticated centralities do not beat the simplest exposure measure, and the learned combination does not
either out of sample.

**Real data, 2023 (pre-registered `FCS-A`).** 963 US banks with at least $1bn of assets; OLS of 2023Q1 deposit
growth on the 2022Q4 balance sheet plus one network measure (HC3 errors, Holm over three tests).

| hypothesis | measure | t | Holm p | supported |
|---|---|---|---|---|
| A1 | GLT fire-sale indirect vulnerability | -0.19 | 1.00 | no |
| A2 | portfolio-overlap eigenvector centrality | -0.39 | 1.00 | no |
| A3 | interbank DebtRank (reconstructed) | +0.30 | 1.00 | no |

The balance sheet carries what signal there is (uninsured share t = -1.99, unrealised securities losses -2.53,
cash -2.28; R² 5.5%: most of the variation in outflows is unexplained). Placebo 2018Q4 → 2019Q1: t = 0.79, -1.32,
-0.11. The model-based run fragility measure did not beat the uninsured share alone (Spearman difference -0.066,
95% CI -0.160 to 0.023), contrary to the stated prediction. Failures: three in the sample are too few for inference
(size alone already ranks them with AUC 0.98).

**Real data, 2008-2011 (pre-registered `FCS-B`).** Logit fitted on 5,061 banks at 2007Q4 (148 failures in
2008-09), tested on 5,123 banks at 2009Q4 (195 failures in 2010-11). Adding GLT fire-sale vulnerability raises
the test AUC from 0.892 to 0.938 (difference 0.046, 95% CI 0.037-0.055): B1 is supported, against the
prediction. Exploratory decomposition: the same functional form without the network (own loss / equity) adds
0.044 (0.036-0.054) on its own; the spillover adds 0.006 (0.004-0.007) beyond it. The gain is mostly a better
non-linear use of each bank's own loan book, not contagion.

## 3. How does network structure matter?

**Contagion window (`FCS-S1`, synthetic).** Directed random networks of 1,000 banks, interbank assets 20% and
capital 4% of assets, 300 simulations per mean degree z. The generating-function result (Gai-Kapadia) predicts
global cascades for z between 1.5 and 7; simulation agrees within 3 percentage points for z = 3-6 and within 11
at the edge (z = 7: 33% analytic, 44% simulated). Beyond the window the first-order theory says zero, yet at
z = 8 11% of single defaults still spread, and when they do they take down 100% of banks; at z = 1 13% spread
but reach only 12%. Well-connected systems are robust most of the time and fail completely when they fail.

**Structures (`FCS-S2`, synthetic).** 100 banks, identical balance sheets, 4,000 correlated draws of fundamental
defaults shared by all structures:

| structure | P(any contagion), capital 4% | mean contagion defaults, 4% → 8% | ES95 of assets lost, 4% |
|---|---|---|---|
| complete | 0.4% | 0.3 → 0.0 | 19% |
| core-periphery | 16.9% | 11.8 → 2.1 | 97% |
| scale-free | 44.0% | 27.2 → 5.3 | 93% |
| Erdős-Rényi | 51.5% | 44.4 → 16.4 | 100% |
| small world | 56.7% | 37.0 → 4.2 | 100% |
| ring | 62.6% | 60.6 → 60.6 | 100% |

Full diversification (complete) spreads a loss so thinly that no one fails; a ring passes the whole exposure on,
so extra capital does not help until it covers it. Between those, doubling capital changes the chance that
*some* contagion happens much less (Erdős-Rényi 52% → 41%, core-periphery 17% → 17%) than how far it goes
(3 to 9 times fewer contagion defaults).

## 4. Which interventions reduce cascades?

**Equal budgets (`FCS-S4`, synthetic).** 100 banks; every capital rule spends the same extra capital (25% of
total capital); change in mean contagion defaults vs baseline, same random draws (95% CI):

| intervention | Erdős-Rényi (base 43.2) | scale-free (31.6) | core-periphery (10.5) |
|---|---|---|---|
| capital, uniform proportional | -5.2 (-5.9, -4.6) | -7.1 (-7.8, -6.3) | -4.5 (-5.0, -4.0) |
| capital by exposure | -5.2 | -7.3 | -4.5 |
| capital to the top 10 by eigenvector | -4.7 | **-12.0** (-12.8, -11.2) | -6.4 |
| capital to the top 10 by DebtRank | -3.0 | -1.9 | -6.4 |
| capital to the top 10 by size | -0.9 | -0.5 | -6.4 |
| portfolio compression (bilateral netting) | -0.7 | -0.9 | -5.6 |
| exposure cap at 25% of capital (no capital) | -43.2 | -31.6 | -10.4 |

Targeting is not reliably better than uniform buffers: it wins on scale-free networks with eigenvector targeting
and on core-periphery networks (where all three measures pick the core), and loses otherwise. Exposure caps remove
almost all contagion because they cut the channel itself; they do so by limiting lending, a cost this model does
not price.

**The 2022 US bank network (simulation).** Rate rise of 280bp with runs on banks that lose half their equity: 3
defaults (Charles Schwab Bank, Silicon Valley Bank, USAA FSB), 40.4% of system equity lost on marked assets, $492bn
of fire sales. A blanket deposit guarantee or a liquidity backstop removes the fire sales and 4.2 points of the
loss but none of the defaults: these banks are insolvent on a mark-to-market basis from the rate rise alone. 25% more
capital everywhere ($392bn) prevents one default; the same capital given to the five most systemic banks
prevents none. Mark-to-market insolvency is not failure: only SVB failed, because its losses became realised
through a run; HTM accounting, funding stickiness and franchise value are outside the model.

## 5. How sensitive are conclusions to missing links?

**Reconstruction on the true network (pre-registered `FCS-D`).** BIS claims among 18-24 reporting banking
systems, 86 quarters (2005-Q1 to 2026-Q2); only each system's totals are given to the reconstruction; capital =
half its interbank claims:

| hypothesis | result | supported |
|---|---|---|
| D1 max entropy underestimates mean defaults per single trigger | 86 of 86 quarters; mean -0.20 defaults (block-bootstrap 95% CI -0.24 to -0.16) | yes |
| D2 minimum density overestimates them | 86 of 86 quarters; mean +4.40 (4.10 to 4.70) | yes |
| D3 fitness ensemble has lower DebtRank error than max entropy | worse in every quarter; MAE difference +0.018 (0.014 to 0.022) | no |
| D4 max-entropy DebtRank ranking close to the truth | Spearman ≥ 0.8 in 100% of quarters, median 0.991, top-5 overlap 98% | yes |

Exploratory, with the reported capital of each system (from 2013): the same signs with smaller errors (-0.023 and
+0.055 defaults). Spreading exposures evenly hides the concentration that drives cascades; packing them into as
few links as possible invents it; the ranking of who matters is far more robust than the size of the cascade.

**Industrial networks (descriptive, `FCS-I-industrial-missing-links`).** Rank agreement (Kendall τ) with the
full network after dropping every link that is not a named filing or official statistic: aerospace 0.82, AI
infrastructure 0.34, data centers 0.70, energy 0.73, industrial equipment 1.00, semiconductors 0.25 (median
0.71). Deleting 30% of links at random (100 draws): median τ 0.76, top-5 overlap 74%, total impact 71% of the full
network's. Against FactSet Revere (WRDS, counts only), the filings capture 59 of the 443 current supplier-customer
links among the same companies (13%). Rankings in the sparse AI and semiconductor networks depend on the unnamed
customers that only concentration disclosures reveal.

**Supplier contagion in stock returns (pre-registered `FCS-C`).** 2,105 bankruptcy episodes (8-K Item 1.03,
2004-2024); 80 customers with Compustat-linked suppliers, 215 supplier pairs. Mean 3-day market-adjusted return
-0.97% (clustered t -1.73, one-sided p 0.044, Holm 0.087): C1 not supported; slope on dependence -0.015 (t -0.57):
C2 not supported. The same pairs a year earlier show -1.01% (t -2.57), so the drop is not specific to the filing.
The hand check of 50 links found 49 correct and 1 ambiguous. The textbook supplier effect (about -1%) is matched in
size here but cannot be told apart from the suppliers' general weakness before their customers fail.

## Limitations

* The engine is a stylised round-based composition of classical models; its parameters are stated and
  adjustable, not calibrated to observed cascades.
* Filing-based industrial networks contain only disclosed relationships and labelled defaults for undisclosed
  shares; private companies' equity is unknown, so they never default endogenously.
* The US interbank layer is reconstructed; bank-level importance inherits question 5's caveats.
* Most result files were computed while other files in the working tree were being edited (`code.dirty`);
  `scripts/reproduce.py` re-runs them from a clean commit and compares the numbers (`results/reproduction.json`,
  `docs/EXPERIMENTS.md`).
