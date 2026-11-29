"""Polite cached HTTP for the data fetchers.

* Responses are cached on disk under data/cache/http (keyed by URL hash), so reruns cost nothing and a
  fetch can resume after an interruption.
* SEC hosts require a declared User-Agent with contact details. The project reads it from the environment
  variable SEC_USER_AGENT at run time and sends it ONLY to *.sec.gov; it is never written to any file.
  Every other host receives a generic agent string.
* A minimum interval between requests per host keeps us inside published rate limits (SEC: 10/s).
"""
from __future__ import annotations

import hashlib
import os
import time
from pathlib import Path
from urllib.parse import urlparse

import requests

from .provenance import DATA

CACHE = DATA / "cache" / "http"
GENERIC_UA = "fcsim-research-script/1.0 (python-requests)"
_last: dict[str, float] = {}
MIN_INTERVAL = {"www.sec.gov": 0.15, "data.sec.gov": 0.15, "efts.sec.gov": 0.3, "banks.data.fdic.gov": 0.3,
                "api.fdic.gov": 0.3, "stats.bis.org": 0.5, "home.treasury.gov": 0.5, "apps.bea.gov": 0.5}


def _headers(url: str) -> dict[str, str]:
    host = urlparse(url).netloc.lower()
    if host.endswith("sec.gov"):
        ua = os.environ.get("SEC_USER_AGENT")
        if not ua:
            raise RuntimeError("SEC requests need the SEC_USER_AGENT environment variable "
                               "(e.g. 'Name contact@example.com'); see docs/DATA.md")
        return {"User-Agent": ua, "Accept-Encoding": "gzip, deflate"}
    return {"User-Agent": GENERIC_UA, "Accept-Encoding": "gzip, deflate"}


def cache_path(url: str, suffix: str = "") -> Path:
    h = hashlib.sha256(url.encode("utf-8")).hexdigest()[:32]
    return CACHE / h[:2] / (h + suffix)


def get(url: str, *, use_cache: bool = True, timeout: float = 60.0, retries: int = 4, binary: bool = False,
        params: dict | None = None) -> bytes:
    """GET with disk cache, per-host pacing and exponential back-off on 429/5xx/timeouts."""
    if params:
        req = requests.Request("GET", url, params=params).prepare()
        url = req.url
    cp = cache_path(url)
    if use_cache and cp.exists():
        return cp.read_bytes()
    host = urlparse(url).netloc.lower()
    delay = 2.0
    for attempt in range(retries + 1):
        wait = MIN_INTERVAL.get(host, 0.2) - (time.time() - _last.get(host, 0.0))
        if wait > 0:
            time.sleep(wait)
        _last[host] = time.time()
        try:
            r = requests.get(url, headers=_headers(url), timeout=timeout)
        except requests.RequestException:
            if attempt == retries:
                raise
            time.sleep(delay)
            delay *= 2
            continue
        if r.status_code == 200:
            cp.parent.mkdir(parents=True, exist_ok=True)
            tmp = cp.with_suffix(".tmp")
            tmp.write_bytes(r.content)
            os.replace(tmp, cp)
            return r.content
        if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
            time.sleep(delay)
            delay *= 2
            continue
        raise RuntimeError(f"GET {url} -> HTTP {r.status_code}: {r.text[:200]}")
    raise RuntimeError(f"GET {url} failed")


def get_json(url: str, **kw):
    import json
    return json.loads(get(url, **kw).decode("utf-8"))
