# Data

Every downloaded or derived file is recorded in `data/manifest.json`: source, URL, UTC retrieval time, sha256, size,
licence and whether it may be redistributed. Experiment results cite dataset ids with their hashes, so every number
traces back to the bytes it came from. Files whose hashes are recorded are written with LF line endings and marked
`-text` in `.gitattributes`, so a clone on any OS reproduces the hashes.

## Sources

| source | used for | licence | in the repository |
|---|---|---|---|
| FDIC BankFind Suite API (`banks.data.fdic.gov`) | US bank balance sheets (call reports for eight quarter ends, 2006-2023), failures 2008-2011 and 2023 | public domain | derived feature tables (`data/processed/us_banks/`); raw downloads are refetched by script |
| BIS consolidated banking statistics (`stats.bis.org` SDMX API) | cross-border claims among reporting banking systems, 2005-Q1 to 2026-Q2; reported capital and total assets | BIS terms: free reuse with attribution | the network file; raw CSVs refetched by script |
| U.S. Treasury daily par yield curve | 2022 repricing of bank securities | public domain | derived shocks inside the network file |
| SEC EDGAR (`data.sec.gov`, `www.sec.gov`) | company facts (XBRL), annual reports, 8-K/6-K material agreements, full-text search for 8-K Item 1.03 | public records | evidence extracts (`data/processed/sec_evidence/`), curated relationships, the bankruptcy filing list |
| ECB reference rates (`data-api.ecb.europa.eu`) | converting non-USD filers' facts | ECB reuse policy | the rate and method used are stored with each converted attribute |
| S&P Global Ratings, Form NRSRO Exhibit 1 (public SEC filing) | rating transition matrices for the Markov-chain material | public filing | parsed tables only |
| WRDS: Compustat customer segments (`wrdsapps.seglink`), CRSP daily returns, FactSet Revere | Study C event study; coverage check of the industrial networks | **licensed** | **nothing**: only aggregate statistics are published |

### Licensed data (WRDS)

WRDS extracts are cached under `data/wrds/` (git-ignored) and recorded in the manifest as non-redistributable.
Pair-level abnormal returns stay in `results/private/` (git-ignored). Published: means, t-statistics, counts by
year and by dependence bucket (Study C), and link counts for the Revere coverage check. Customer names from the
hand check of 50 random links are not published either; only the counts (49 correct, 1 ambiguous, 0 wrong) are.
Access uses the standard PostgreSQL password file written by the `wrds` package; the code never reads, asks for
or stores a password.

### SEC access

SEC asks automated clients to identify themselves. The scripts read a contact string from the environment variable
`SEC_USER_AGENT` at run time (for example `export SEC_USER_AGENT="Your Name your@email"`); it is never written to a
file. Requests are throttled below SEC's limit of 10 per second and every response is cached, so reruns do not
refetch.

## What is real, derived or assumed

Every edge carries an evidence level (`docs/SCHEMAS.md`) and every node attribute a source.

* **US banks, 2022-12-31** (40 largest banks by assets plus 9 asset classes): balance sheets, uninsured deposits,
  securities and loans by repricing bucket are reported (FDIC). The 2022 losses on each asset class are derived
  from the repricing buckets and the Treasury curve. Market depths are **hypothetical** (Greenwood-Landier-Thesmar
  magnitude, adjustable). Interbank exposures are **derived**: bilateral exposures between US banks are not
  public, so the layer is a maximum-entropy reconstruction from each bank's interbank totals.
* **Cross-border bank claims** (BIS): bilateral claims of each reporting banking system on the banks of the
  others, with reported capital: official statistics throughout. Systems with no reported capital never default
  in the model (they still transmit losses).
* **Industrial networks** (aerospace, AI infrastructure, data centers and power, energy, industrial equipment,
  semiconductors): every relationship comes from a filing and quotes it. Amounts are stated where the filing
  states them; otherwise links carry no amount and the engine uses labelled defaults (`default_input_share`,
  `default_drawn_share`, `default_criticality`). Unnamed customers ("Customer A, 14% of revenue") are placeholder
  nodes labelled `filed_anonymized`. Commodity exposures used by the commodity shock are **hypothetical** inputs
  for that scenario only. Companies without public equity (OpenAI, private lenders) have `no_default`; they can
  still be forced into default by a scenario.
* **Synthetic networks**: Erdős-Rényi, scale-free, core-periphery, small-world, ring and complete networks with
  known parameters and seeds.

### How the industrial relationships were curated

1. `scripts/extract_sec_evidence.py`: for each registrant in `data/curated/universe.yaml`, the latest annual
   report (10-K, 20-F or 40-F): XBRL concentration facts (`ConcentrationRiskPercentage1`), sentences that name
   another universe company, customer-concentration sentences; company facts for balance sheets; for AI
   infrastructure and data-center companies also 8-K/6-K material agreements since 2024.
2. `scripts/build_review_queue.py`: one compact review record per company.
3. Review: each candidate sentence was read and either turned into a typed relationship (supply, customer,
   loan, credit facility, contract, equity holding, guarantee, ownership) with its verification level and the
   exact quote, or dropped (competitor lists, boilerplate). Output: `data/curated/review/*.csv`.
4. `scripts/build_industrial.py` accepts a row only if both ends are universe entities (or a named placeholder
   for an unnamed customer), the type and level are valid, and **the quote is found verbatim** in the cached
   filing text after normalising whitespace and quote marks (or, for a concentration percentage, the XBRL fact
   matches). 386 rows reviewed: 382 passed, 2 failed the quote check, 2 were excluded after a second review
   (`data/curated/review/exclusions.csv`: a Cisco filing about Splunk whose merger subsidiary was named "Spirit",
   and a gain/loss table label that was not a holding). Multi-part contracts between the same parties are
   summed; a credit facility's amount is split equally across its named lenders (the edge's `allocation`
   attribute says so).
   Result: 374 unique relationships (`data/curated/relationships.csv`: 46 quantified, 269 named, 59 anonymized),
   with the validation log in `data/processed/industrial/validation_log.csv`.
5. Universe names without a current SEC registration: Qorvo (merged into Skyworks; treated as an alias),
   Spirit AeroSystems (now a Boeing subsidiary: kept as a node owned by Boeing), Air Lease (dropped).

Coverage check against FactSet Revere (via WRDS, counts only): among the same companies, the filings capture 59 of
the 443 supplier-customer links Revere lists as current (13%), and 34% of the filing-based supply links appear in
Revere. Filing-based networks are sparse by construction; the missing-links experiment measures how much that
matters.

## Rebuilding

```
pip install -e .[dev,data,research,api]
export SEC_USER_AGENT="Your Name your@email"          # SEC fair-access rule
python scripts/extract_sec_evidence.py               # SEC evidence (cached, resumable)
python scripts/build_review_queue.py
python scripts/build_industrial.py                   # validated relationships -> industrial networks
python scripts/export_web.py                         # all networks -> web/data (FDIC, BIS, Treasury fetched)
python scripts/fetch_bank_features.py                # Studies A/B features (no outcome data)
python scripts/run_bank_studies.py                   # Studies A, B (downloads the outcome quarters)
python scripts/run_study_c.py                        # Study C (needs WRDS access)
python scripts/run_study_d.py                        # Study D (BIS)
python scripts/run_synthetic.py                      # S1-S4
python scripts/run_industrial_research.py            # industrial importance + missing links (Revere part needs WRDS)
python scripts/export_research_web.py && python scripts/make_parity_vectors.py && python scripts/export_metadata.py
```

Without WRDS access everything except Study C and the Revere coverage numbers rebuilds; those two keep their
published aggregates.
