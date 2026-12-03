"""Re-run experiments into a temporary folder and compare their numbers with the stored results.

    python scripts/reproduce.py                   # every experiment
    python scripts/reproduce.py --only S1 S2 I    # by the part after "FCS-" (prefix match)

Stored results are never touched: each runner script is executed with FCSIM_RESULTS_DIR pointing at a temporary
folder, and the `result` block of every experiment it writes is compared with results/<id>/result.json (floats to
a relative tolerance of 1e-9). The data manifest is restored afterwards, so re-running does not rewrite the
recorded retrieval times; a changed dataset hash is reported as a failure. Needs the downloaded data (and the WRDS
cache for Study C and the Revere coverage numbers). Writes results/reproduction.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fcsim.data.provenance import utc_now, write_text_lf  # noqa: E402
from fcsim.research.common import git_commit  # noqa: E402

RUNNERS = [  # (script and arguments, experiments it writes)
    (["scripts/run_synthetic.py"], ["FCS-S1-gai-kapadia-window", "FCS-S2-network-structure",
                                    "FCS-S3-centrality-predicts-contagion", "FCS-S4-interventions"]),
    (["scripts/run_industrial_research.py"], ["FCS-I-industrial-systemic", "FCS-I-industrial-missing-links"]),
    (["scripts/run_study_d.py"], ["FCS-D-bis-reconstruction", "FCS-D-bis-reconstruction-real-capital"]),
    (["scripts/run_bank_studies.py"], ["FCS-A-us-banks-2023", "FCS-B-us-banks-2008"]),
    (["scripts/run_study_c.py"], ["FCS-C-supplier-contagion"]),
]
VOLATILE = {"note"}  # free-text fields that may be reworded without changing a number


def first_difference(a, b, path="result", rel=1e-9, abs_=1e-12):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in VOLATILE:
                continue
            if k not in a or k not in b:
                return f"{path}.{k}: only in {'stored' if k in a else 'rerun'}"
            d = first_difference(a[k], b[k], f"{path}.{k}", rel, abs_)
            if d:
                return d
        return None
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return f"{path}: length {len(a)} vs {len(b)}"
        for i, (x, y) in enumerate(zip(a, b)):
            d = first_difference(x, y, f"{path}[{i}]", rel, abs_)
            if d:
                return d
        return None
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if math.isclose(a, b, rel_tol=rel, abs_tol=abs_):
            return None
        return f"{path}: stored {a!r} vs rerun {b!r}"
    return None if a == b else f"{path}: stored {a!r} vs rerun {b!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="experiment id parts after 'FCS-' (prefix match)")
    a = ap.parse_args()
    want = lambda eid: not a.only or any(eid.removeprefix("FCS-").startswith(p) for p in a.only)  # noqa: E731
    manifest = ROOT / "data" / "manifest.json"
    man_before = manifest.read_bytes()
    report = {"schema": "fcsim.reproduction/1", "checked_at_utc": utc_now(), "code": git_commit(), "experiments": {}}
    try:
        with tempfile.TemporaryDirectory(prefix="fcsim-repro-") as tmp:
            env = dict(os.environ, FCSIM_RESULTS_DIR=tmp, PYTHONIOENCODING="utf-8")
            for cmd, ids in RUNNERS:
                ids = [i for i in ids if want(i)]
                if not ids:
                    continue
                t0 = time.time()
                print(f"running {' '.join(cmd)} ...", flush=True)
                proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env, capture_output=True, text=True,
                                      encoding="utf-8", errors="replace")
                secs = round(time.time() - t0, 1)
                for eid in ids:
                    stored = json.loads((ROOT / "results" / eid / "result.json").read_text(encoding="utf-8"))
                    entry = {"runner": " ".join(cmd), "seconds": secs, "stored_created_at_utc": stored["created_at_utc"],
                             "stored_code": stored["code"]}
                    new = Path(tmp) / eid / "result.json"
                    if proc.returncode != 0 or not new.exists():
                        entry.update(status="not reproduced", error=(proc.stderr or proc.stdout).strip().splitlines()[-3:])
                    else:
                        diff = first_difference(stored["result"], json.loads(new.read_text(encoding="utf-8"))["result"])
                        entry.update(status="identical" if diff is None else "different", first_difference=diff)
                    report["experiments"][eid] = entry
                    print(f"  {eid:<42} {entry['status']}" + (f"  ({entry.get('first_difference')})" if entry.get("first_difference") else ""), flush=True)
    finally:
        changed = []
        after = json.loads(manifest.read_text(encoding="utf-8"))
        before = json.loads(man_before.decode("utf-8"))
        for k, rec in after.items():
            if k in before and before[k].get("sha256") != rec.get("sha256"):
                changed.append(k)
        manifest.write_bytes(man_before)  # keep the original retrieval times
        report["datasets_with_changed_hash"] = changed
    write_text_lf(ROOT / "results" / "reproduction.json", json.dumps(report, indent=1) + "\n")
    ok = all(e["status"] == "identical" for e in report["experiments"].values()) and not changed
    print("all identical" if ok else "NOT all identical (see results/reproduction.json)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
