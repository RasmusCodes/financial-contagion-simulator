"""Download the FEATURE quarters of the pre-registered bank studies (no outcome data) and build features.

Study A: 2022-12-31 (main) and 2018-12-31 (placebo).  Study B: 2007-12-31 (train) and 2009-12-31 (test),
plus 2006-12-31 and 2008-12-31 for one-year asset growth.
Outputs: data/processed/us_banks/study_a_<date>.csv, study_b_<date>.csv and a JSON with the class shocks.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fcsim.data import fdic, us_banks  # noqa: E402
from fcsim.data.provenance import PROCESSED, record, write_csv_lf, write_text_lf  # noqa: E402

OUT = PROCESSED / "us_banks"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    meta = {}
    for repdte, c0, c1 in (("20221231", "2021-12-31", "2022-12-30"), ("20181231", "2017-12-29", "2018-12-31")):
        df = fdic.load_financials(repdte)
        res = us_banks.study_a_features(df, c0, c1)
        p = OUT / f"study_a_{repdte}.csv"
        write_csv_lf(res["features"], p)
        record(f"study_a_features_{repdte}", p, source="fdic", kind="derived",
               notes=f"{len(res['features'])} banks >= $1bn; pre-registered Study A features")
        meta[repdte] = {"n_banks": len(res["features"]), "class_shocks": res["shocks"],
                        "aggregate_vulnerability": res["aggregate_vulnerability"],
                        "bucket_returns": {k: v for k, v in res["bucket_returns"].items()}}
        print(repdte, len(res["features"]), "banks; class shocks:",
              {k: round(v, 4) for k, v in res["shocks"].items()})
    for repdte, lag in (("20071231", "20061231"), ("20091231", "20081231")):
        df = fdic.load_financials(repdte)
        dl = fdic.load_financials(lag)
        f = us_banks.study_b_features(df, dl)
        p = OUT / f"study_b_{repdte}.csv"
        write_csv_lf(f, p)
        record(f"study_b_features_{repdte}", p, source="fdic", kind="derived",
               notes=f"{len(f)} banks >= $100m; pre-registered Study B features")
        meta[repdte] = {"n_banks": len(f)}
        print(repdte, len(f), "banks")
    write_text_lf(OUT / "feature_meta.json", json.dumps(meta, indent=1) + "\n")


if __name__ == "__main__":
    main()
