"""WRDS access (licensed data: Compustat, CRSP). Nothing pulled here is ever committed or published; only
aggregate statistics computed from it are.

Authentication follows the standard PostgreSQL password file (%APPDATA%\\postgresql\\pgpass.conf on Windows,
~/.pgpass elsewhere), written once by the official `wrds` package login. This module never asks for, reads
or stores the password: libpq reads the file. The username comes from WRDS_USERNAME or from the user field
of the file's WRDS line.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from .provenance import DATA, record

HOST, PORT, DB = "wrds-pgdata.wharton.upenn.edu", 9737, "wrds"
WRDS_DIR = DATA / "wrds"   # git-ignored


def pgpass_path() -> Path:
    if os.name == "nt":
        return Path(os.environ["APPDATA"]) / "postgresql" / "pgpass.conf"
    return Path.home() / ".pgpass"


def username() -> str | None:
    if os.environ.get("WRDS_USERNAME"):
        return os.environ["WRDS_USERNAME"]
    p = pgpass_path()
    if not p.exists():
        return None
    prefix = f"{HOST}:{PORT}:{DB}:"
    for ln in p.read_text(encoding="utf-8").splitlines():
        if ln.startswith(prefix):
            return ln[len(prefix):].split(":", 1)[0]
    return None


def engine():
    from sqlalchemy import create_engine
    user = username()
    if not user:
        raise RuntimeError("No WRDS login found: log in once with the `wrds` package or set WRDS_USERNAME.")
    return create_engine(f"postgresql+psycopg2://{user}@{HOST}:{PORT}/{DB}",
                         connect_args={"sslmode": "require", "connect_timeout": 120,
                                       "options": "-c statement_timeout=3600000"}, pool_pre_ping=True)


def query(sql: str, eng=None) -> pd.DataFrame:
    from sqlalchemy import text
    eng = eng or engine()
    with eng.connect() as c:
        return pd.read_sql(text(sql), c)


def pull(name: str, sql: str, eng=None) -> pd.DataFrame:
    """Run a query once and cache the result as parquet under data/wrds/ (recorded as non-redistributable)."""
    p = WRDS_DIR / f"{name}.parquet"
    if p.exists():
        return pd.read_parquet(p)
    df = query(sql, eng)
    WRDS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    record(f"wrds_{name}", p, source="wrds", url="wrds-pgdata.wharton.upenn.edu", notes=" ".join(sql.split())[:300])
    return df
