# Experiments

Every experiment writes `results/<id>/result.json` (schema `fcsim.experiment-result/1`), its CSV tables and a
quant-research-os manifest (`qros-run.json`), and registers itself in `results/experiments.json`. The findings are
discussed in `docs/REPORT.md`; the pre-registered hypotheses and every deviation are in `docs/PREREGISTRATION.md`.

| id | data class | question | verdict | command |
|---|---|---|---|---|
| `FCS-A-us-banks-2023` | historical, pre-registered | Did fire-sale vulnerability, overlap centrality or interbank DebtRank (2022Q4) predict 2023Q1 deposit outflows beyond the balance sheet? | not supported (A1-A3) | `python scripts/run_bank_studies.py` |
| `FCS-B-us-banks-2008` | historical, pre-registered | Does fire-sale vulnerability add to failure prediction, trained on 2007Q4 and tested on 2009Q4? | supported (mostly through a non-network term, exploratory) | same |
| `FCS-C-supplier-contagion` | historical, pre-registered | Do suppliers' stocks fall when a major customer files for bankruptcy, and more with dependence? | not supported (C1, C2) | `python scripts/run_study_c.py` (WRDS) |
| `FCS-D-bis-reconstruction` | historical, pre-registered | How wrong are maximum-entropy, minimum-density and fitness reconstructions of the BIS network? | supported: D1, D2, D4; D3 not | `python scripts/run_study_d.py` |
| `FCS-D-bis-reconstruction-real-capital` | historical, exploratory | The same with reported capital instead of the stylised buffer | same signs, smaller errors | same |
| `FCS-I-industrial-systemic` | descriptive | Whose default costs the others most in the six industrial networks, and is the ranking robust to undisclosed parameters? | descriptive | `python scripts/run_industrial_research.py` |
| `FCS-I-industrial-missing-links` | descriptive | Do the rankings survive dropping unverified links and random deletions; how complete are filing-based networks? | descriptive | same |
| `FCS-S1-gai-kapadia-window` | synthetic | For which mean degrees can one default trigger a global cascade; does the analytic result match simulation? | agree inside the window; rare total collapses beyond it | `python scripts/run_synthetic.py --only s1` |
| `FCS-S2-network-structure` | synthetic | How do six structures with identical balance sheets differ in contagion? | see rows | `… --only s2` |
| `FCS-S3-centrality-predicts-contagion` | synthetic (train / test networks) | Which centrality predicts the losses a node's default causes? | in-strength best in both regimes | `… --only s3` |
| `FCS-S4-interventions` | synthetic | Which interventions reduce cascades with equal capital budgets? | see rows | `… --only s4` |

Seeds are fixed in the code and recorded in each result (`seed`); the real-data studies have no randomness
except bootstrap and permutation resamples and the fitness-ensemble draws, whose seeds are fixed in the study code.

## Reproducing

`python scripts/reproduce.py` re-runs every experiment into a temporary folder and compares the numbers with the
stored results (floats to a relative 1e-9), restoring the data manifest afterwards so recorded retrieval times
stay as they were. It needs the downloaded data and, for Study C and the Revere coverage numbers, the WRDS cache.
The latest check is in `results/reproduction.json`.

The `code` field of each result records the commit it ran from and whether tracked files differed (`dirty`).
Most results were computed while other files were being edited (data downloads alone rewrite the tracked
`data/manifest.json`), so `dirty` is true for most of them. The reproduction check is what ties them to a clean
commit: on 2026-12-03, from commit d8314fa with a clean tree, all eleven experiments reproduced exactly (every
stored number, 501 seconds in total, no dataset hash changed). S2 had first been stored by older code without
one metric; it was re-run from a clean commit, and every number it had before came out identical.

## Failures, corrections and dead ends

Things that went wrong or changed along the way, in the order they happened. None of them changed a
pre-registered hypothesis or test; changes to the pre-registered studies after their outcome data was
downloaded are listed in `docs/PREREGISTRATION.md` ("Changes after outcome data was downloaded").

1. **S&P transition matrices.** The 2025 one-year cohort matrix makes AAA look absorbing (every AAA issuer in
   the cohort kept its rating), so "AAA never defaults" is an artefact of one year's sample. The ten-year cohort
   matrix has a negative eigenvalue, so no Markov generator produces it exactly; annualising it needs the
   regularised generator (tests assert both facts instead of hiding them). The first CI run then failed on
   Python 3.13 only: with that negative eigenvalue the Denman-Beavers square root never converged and its last
   iterate differed from machine to machine. The logarithm now uses the real part of the principal logarithm
   (negative eigenvalue reflected), matches SciPy, and the iteration raises instead of returning noise.
2. **Gai-Kapadia analytic vs Monte Carlo.** The first comparison disagreed because the simulation used "loss >
   capital" and the theory "≥"; with the same convention they agree inside the window (S1).
3. **Study A, first run.** A1 came back NaN: banks with non-positive equity have infinite fire-sale
   vulnerability. Treated as missing, per the pre-registered rule (n = 963 instead of 977); recorded as a
   deviation.
4. **US bank network collapsed almost entirely** under the 2022 rate rise in the first engine version. Three
   modelling choices were responsible and were changed before any result used the engine: market depths
   (now GLT magnitude: securities \$10tn, loans \$1tn), rate losses (now through each asset class's duration and
   the holders' positions instead of a per-bank equity charge) and pro-rata forced sales (now a pecking order,
   most liquid first). See `docs/math/05-debtrank-and-fire-sales.md`.
5. **Industrial importance metric.** Equity-weighted impact let a handful of mega-caps' balance sheets dominate
   every ranking; the published ranking uses the average relative loss of the other nodes (each weighted
   equally). `fcsim importance` and the API report both.
6. **OpenAI scenario did nothing.** Companies with unknown equity were marked "cannot default", which also made
   them impossible to use as a scenario trigger. Split into `no_default` (never defaults endogenously) and
   `immune` (can never be in default: governments).
7. **Revere coverage returned 0 links.** FactSet Revere marks current relationships with `end_ = 4000-01-01`,
   not a null end date; fixed before the number was published.
8. **Curated relationships.** 2 of 386 reviewed rows failed the verbatim-quote check and 2 more were removed on a
   second review (a Cisco filing about Splunk whose merger subsidiary was named "Spirit"; a gain/loss table
   label that was not a holding). Contracts with several orders between the same parties were first counted
   once; they are now summed (CoreWeave-OpenAI: \$18.4bn).
9. **Network view.** Showing every edge made the reconstructed bank network unreadable; when derived or
   hypothetical links are more than half of a network's edges, the terminal now starts with the verified ones
   (the rest is one click away).
10. **Predictions that failed** (all pre-registered): run fragility did not beat the uninsured share (A); B1
    passed although predicted to fail; C1 and C2 failed although predicted to pass; the fitness ensemble was worse
    than maximum entropy in every quarter (D3).
