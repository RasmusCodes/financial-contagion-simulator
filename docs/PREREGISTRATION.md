# Pre-registration of the real-data tests

Written and committed to git on 2026-11-28, before any outcome data (2023 deposit flows, 2008-2011
failures, supplier stock returns around customer bankruptcies, reconstruction errors) was downloaded or
looked at. The commit that adds this file is the timestamp. Anything changed after that commit is listed
in the "Deviations" section at the bottom with the reason. Synthetic experiments are not pre-registered
(their answers are known by construction or computed exactly) and are labelled as such in the report.

Common rules for every test below:

* Features are measured strictly before outcomes (chronological split). Nothing is tuned on outcomes:
  every model parameter is fixed in this file or in code committed with it.
* Each test reports its effect size, a confidence interval and a p-value; the family of primary
  hypotheses of each study is corrected with Holm's method. A hypothesis is "supported" only if it
  passes after correction and the sign matches the prediction.
* Results that fail are reported in the same place and the same detail as results that pass.

---

## Study A - US banks in 2023: does network position predict who was hit?

**Data.** FDIC Call Reports (BankFind Suite API). Features from the 2022-12-31 report (filed by
2023-01-30, public before Silicon Valley Bank failed on 2023-03-10). Outcomes from the 2023-03-31 and
2023-06-30 reports and the FDIC failed-bank list.

**Sample.** Insured institutions with total assets of at least $1 billion at 2022-12-31 (the size from
which estimated uninsured deposits are reported). For deposit outcomes: institutions that also filed for
2023-03-31, excluding absolute deposit changes above 50% (mergers). Banks that failed before filing the
2023-03-31 report are reported separately (failure outcome).

**Outcomes.** O1 failure between 2023-01-01 and 2023-12-31 (descriptive only: five events).
O2 (primary) deposit growth 2022Q4 -> 2023Q1, g = DEP(2023Q1) / DEP(2022Q4) - 1.
O3 (secondary) the same for estimated uninsured deposits.

**Features (all from 2022Q4).**

* Balance-sheet baseline B: log total assets; uninsured share = DEPUNA / DEP; unrealised securities loss
  = [(HTM amortised cost - HTM fair value) + (AFS amortised cost - AFS fair value)] / total assets;
  book equity / assets; cash / assets.
* N1 fire-sale indirect vulnerability (Greenwood-Landier-Thesmar): banks x 9 asset classes (Treasury and
  agency securities, residential MBS, municipal securities, other securities, 1-4 family loans, CRE and
  multifamily loans, construction loans, C&I loans, all other loans). Shock F = minus each class's
  mark-to-market loss from the 2022 rate rise implied by its maturity buckets (code in
  fcsim.data.us_banks). Price impact 1e-13 per dollar sold for every class (GLT's assumption: selling $10bn
  moves the price by 0.1%). IV_i = spillover loss / equity.
* N2 overlap centrality: eigenvector centrality of the bank x bank similarity network W = M~ M~' where
  M~[i, k] = holding of bank i in class k / total holdings of class k.
* N3 interbank DebtRank: maximum-entropy reconstruction of bilateral interbank exposures from each bank's
  interbank assets and liabilities, DebtRank of each bank's own default (equal value weights).
* M1 run fragility (model-based, balance sheet only): book equity after selling assets at fair value to
  meet a withdrawal of 50% of uninsured deposits (cash first, then securities, realised losses booked),
  divided by total assets; fragility = minus that ratio.

**Hypotheses (primary family, Holm-corrected, alpha 0.05).**

* A1. N1 adds to B: in OLS of g on standardised B + N1 (HC3 errors), the N1 coefficient is negative
  (higher indirect vulnerability, larger outflows), t <= -1.96.
* A2. N2 adds to B: same test for N2.
* A3. N3 adds to B: same test for N3.

**Secondary.** M1 vs uninsured share alone: Spearman correlation with -g, difference of the two
correlations with a bootstrap 95% interval (2,000 resamples). Percentile ranks of the failed banks under
each measure. Placebo: the same regressions with 2018Q4 features and 2018Q4 -> 2019Q1 deposit growth;
a feature that "predicts" outflows equally well in a calm quarter is not evidence about contagion.

**Prediction stated in advance.** The 2023 run is usually explained by uninsured deposits and
unrealised losses; I expect A1-A3 not to be supported (network features add little beyond the balance
sheet), and M1 to beat the uninsured share alone.

## Study B - US banks 2008-2011: secondary, chronological train/test

**Data.** Call Reports 2007-12-31 (train features) and 2009-12-31 (test features); failures from the FDIC
list. Train outcome: failure in 2008-01-01 .. 2009-12-31; test outcome: failure in 2010-01-01 ..
2011-12-31 among banks alive at 2009-12-31. All insured institutions with assets of at least $100 million.

**Models.** Logistic regression on B' = {log assets, equity/assets, construction loans / loans,
CRE + multifamily / loans, brokered deposits / deposits, one-year asset growth} (baseline) and on B' + N1
where N1 is GLT indirect vulnerability with fixed class shocks F = construction -15%, CRE and multifamily
-8%, 1-4 family -6%, C&I -4%, consumer -4%, other loans -2%, securities -1% and the same price impact.
Fitted on the train sample only; evaluated on the test sample.

**Hypothesis B1.** Test-sample AUC of B' + N1 exceeds that of B' (DeLong-style paired bootstrap, 2,000
resamples, one-sided 5%). **Prediction:** not supported (failures of 2010-11 were driven by own loan
books).

## Study C - Supply chains: do suppliers suffer when a major customer files for bankruptcy?

**Data (WRDS, licensed; only aggregates published).** Compustat customer segments (customer names and
sales to each customer), CRSP daily returns and the CRSP value-weighted index. Bankruptcy filing dates:
SEC 8-K filings with Item 1.03 (Bankruptcy or Receivership), 2004-2024, for customers that are themselves
SEC registrants. Customer names are matched to registrants by normalised name (rules in
fcsim.data.supplychain); a random sample of 50 matches is checked by hand and the error rate reported.

**Sample.** Supplier-customer pairs where the supplier reported sales to the customer in its last fiscal
year ending before the filing date and has CRSP returns over [-250, +20] trading days.

**Outcomes.** Market-adjusted cumulative abnormal return CAR[-1, +1] and CAR[-10, +10] around the 8-K
filing date; standard errors clustered by event.

**Hypotheses (Holm over C1, C2).**

* C1. Mean CAR[-1, +1] < 0 (one-sided).
* C2. CAR[-1, +1] falls with dependence: slope on the customer's share of supplier sales < 0 (one-sided).

**Placebo.** The same pairs with the event date moved 250 trading days earlier. **Prediction:** C1 and
C2 supported but small (Hertzel et al. 2008 report about -1% for suppliers).

## Study D - Missing links: how wrong are reconstructed networks?

**Data.** BIS consolidated banking statistics: claims of each reporting country's banks on banks resident
in the other reporting countries (the true bilateral matrix), quarterly from 2005.

**Method.** Each quarter: keep only row and column sums, reconstruct with maximum entropy (ME), minimum
density (MD) and the fitness ensemble (FE, 100 draws, number of links = true count; a second variant uses
last year's count). Contagion metric: threshold cascade (LGD 1) after each single node's default, with
capital = kappa x the node's total claims on reporting countries' banks, kappa in {0.25, 0.5, 1};
DebtRank of each node.

**Hypotheses.**

* D1. ME underestimates the mean number of defaults per single-node trigger relative to the true network
  (sign test over quarters, kappa = 0.5).
* D2. MD overestimates it (same test).
* D3. FE has a lower mean absolute error in DebtRank than ME (paired over quarters).
* D4. The top-5 systemic nodes by DebtRank under ME match the true top-5 with Spearman >= 0.8 in at
  least 80% of quarters.

Quarter-to-quarter dependence is handled by a block bootstrap over years.

## Deviations

### Clarifications fixed before any outcome data (committed with the feature and analysis code)

These fill in details the text above left open. They were written into fcsim.data.us_banks and
fcsim.research.study_a / study_b and committed before the 2023, 2019 and 2008-2011 outcome files were
downloaded:

1. GLT portfolio weights must sum to one, so a tenth class, "cash and other assets" (total assets minus the
   nine classes), is added with zero shock and zero price impact.
2. Asset classes from Call Report fields: Treasury and agency = SCUS - SCMTGBK (SCUS includes agency MBS),
   MBS = SCMTGBK, municipal = SCMUNI, other securities = the rest of SC; loans from the RC-C categories.
3. Class shocks for 2023 (2018 for the placebo): each repricing bucket is revalued as a par bond bought at
   the start-of-year Treasury par yield and marked at the end-of-year yield (representative maturities
   0.125 / 0.625 / 2 / 4 / 9 / 20 years; mortgage buckets beyond 5 years use 7 years for prepayment; CMOs
   2 and 6 years). One system-wide shock per class: non-mortgage securities, MBS, 1-4 family loans and
   all other loans. Resulting 2022 shocks: -11.2%, -14.6%, -13.8%, -5.5%.
4. N2: the similarity network has a zero diagonal.
5. N3: interbank assets = balances due from US depository institutions + fed funds and reverse repos
   sold; liabilities = fed funds and repos purchased, rescaled to the same total (much of both faces
   non-banks).
6. M1: after cash, AFS and HTM securities (at fair value) any remaining need is met by borrowing at no
   further loss; selling any HTM security books the whole HTM unrealised loss (tainting under ASC 320).
7. Study A regressions drop banks with a missing feature; one-sided p-values use the t distribution with
   n - k degrees of freedom.
8. Study B: banks with a missing feature (e.g. no lagged assets) are dropped; every ratio is winsorised at
   the TRAIN sample's 1st and 99th percentiles, applied unchanged to the test sample; a 1e-6 ridge term
   guards the logit against separation.

### Study D clarifications (written after the BIS download, before any reconstruction was computed)

9. Network: reporting countries that also appear as counterparties in that quarter (18 in 2005Q1, 24 in
   2026Q2); X[i, j] = claims of country i's domestic banks on banks resident in j, guarantor basis.
10. DebtRank uses Lambda = X / capital (capital = kappa x total claims on the network, kappa = 0.5) and
    value weights proportional to capital; the original (propagate-once) variant.
11. D1/D2: sign test over quarters (ties dropped) plus a block bootstrap over calendar years for the mean
    difference; D3: block-bootstrap interval of the mean paired difference in MAE; D4 is read as "Spearman
    correlation between ME and true DebtRank across all nodes >= 0.8 in at least 80% of quarters", with the
    overlap of the top-5 sets reported alongside.
12. Exploratory (not pre-registered): the same metrics with the banking systems' reported capital (BIS
    series K, available from 2013Q4) instead of kappa x claims.

### Study C clarifications (written before any CRSP return was pulled)

13. Customer identification: WRDS's "Supply Chain with IDs" table (wrdsapps.seglink) already links every
    Compustat customer-segment record to the customer's gvkey, so it replaces the planned name matching.
    The hand check is kept: 50 random links (reported customer name vs. linked company name) are read and
    the error rate reported.
14. Bankruptcy dates: candidate filers come from EDGAR full-text search for "Item 1.03" in 8-K filings and
    are confirmed with the item codes of the filing in the company's EDGAR submission history; the first
    Item 1.03 filing of an episode is the event (later ones within 365 days are the same episode).
15. Sample window: 8-K Item 1.03 exists from 2004-08-23 and CRSP daily data end on 2024-12-31, so events
    run from 2004-08-23 to 2024-11-29 (room for day +20).
16. "Last fiscal year ending before the filing": the supplier's latest Compustat fiscal year end before the
    event must be the source date of a segment record naming the customer (7 days of tolerance), and that
    year must end within 15 months of the event. Dependence = sales to the customer / the supplier's sales
    that year (C2 uses pairs with the amount disclosed). Returns: CRSP daily, market-adjusted with the
    value-weighted index; day 0 = first trading day on or after the 8-K filing date; the supplier's return
    series must start by day -250 and run to day +20 (missing days count as zero abnormal return).

### Changes after outcome data was downloaded

1. (2026-11-29, Study A) The first run returned NaN for A1: banks with non-positive book equity have an
   infinite GLT indirect vulnerability, and one infinite value turned every z-score into NaN. Infinite
   feature values are now treated as missing, which is the pre-registered rule for missing features
   (14 banks dropped: n = 963 instead of 977). No other change; A2 and A3 moved only because the sample
   is the same for all three tests.
2. (2026-11-29, Study B) Added an exploratory analysis, labelled as such in the results: baseline + the
   GLT *direct* loss / equity (no spillover) versus baseline + N1, to see whether B1's gain comes from the
   network spillover or from the non-linear loss-to-capital form. It does not change B1.
