"""Data provenance: every downloaded or derived file gets a manifest record.

``data/manifest.json`` (tracked in git, so the public repository documents exactly what was fetched even though
raw files are not redistributed) maps a dataset id to: source, URL, retrieval time (UTC), sha256, size,
licence / terms and whether the file may be redistributed. Experiment outputs cite dataset ids plus sha256,
so a result can always be traced back to the bytes it was computed from.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MANIFEST = DATA / "manifest.json"

LICENSES = {
    "fdic": ("FDIC BankFind Suite API - U.S. government data, public domain", True),
    "bis": ("BIS statistics - free reuse with attribution (BIS terms of use)", True),
    "sec": ("SEC EDGAR filings - U.S. government public records", True),
    "treasury": ("U.S. Treasury daily par yield curve - public domain", True),
    "bea": ("BEA input-output accounts - U.S. government data, public domain", True),
    "wrds": ("WRDS (Compustat, CRSP) - licensed; never redistributed, only aggregates published", False),
    "sp_nrsro": ("S&P Global Ratings Form NRSRO Exhibit 1 (public SEC filing); parsed tables", True),
}


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def write_text_lf(path: str | Path, text: str) -> None:
    """Write UTF-8 text with LF line endings on every OS (recorded hashes must survive a git clone)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_bytes(text.replace("\r\n", "\n").encode("utf-8"))
    os.replace(tmp, p)


def write_csv_lf(df, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_manifest() -> dict[str, Any]:
    if MANIFEST.exists():
        return json.loads(MANIFEST.read_text(encoding="utf-8"))
    return {}


def record(dataset_id: str, path: str | Path, *, source: str, url: str = "", kind: str = "raw",
           notes: str = "", extra: dict[str, Any] | None = None) -> dict[str, Any]:
    """Add or replace a manifest entry for a file that now exists on disk."""
    p = Path(path)
    lic, redistributable = LICENSES.get(source, ("see source", False))
    rec = {
        "path": p.resolve().relative_to(ROOT).as_posix() if p.resolve().is_relative_to(ROOT) else str(p),
        "source": source, "url": url, "kind": kind, "retrieved_at_utc": utc_now(),
        "sha256": sha256_file(p), "bytes": p.stat().st_size, "license": lic,
        "redistributable": redistributable, "notes": notes,
    }
    if extra:
        rec.update(extra)
    man = load_manifest()
    man[dataset_id] = rec
    write_text_lf(MANIFEST, json.dumps(man, indent=1, sort_keys=True) + "\n")
    return rec


def ref(dataset_id: str) -> dict[str, Any]:
    """Compact provenance reference for experiment outputs."""
    rec = load_manifest().get(dataset_id)
    if rec is None:
        return {"dataset": dataset_id, "missing": True}
    return {"dataset": dataset_id, "sha256": rec["sha256"], "retrieved_at_utc": rec["retrieved_at_utc"],
            "source": rec["source"], "url": rec.get("url", "")}
