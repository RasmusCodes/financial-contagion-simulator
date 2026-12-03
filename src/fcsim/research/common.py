"""Experiment bookkeeping: ids, timestamps, model versions, data provenance and standard JSON/CSV exports.

Every experiment writes results/<experiment_id>/result.json with the envelope below (schema:
schemas/experiment-result.schema.json), plus CSV tables, and registers itself in results/experiments.json.
A qros run manifest (quant-research-os, schema qros.run-manifest/1) is written next to it so the central
research platform can ingest the run without importing this package.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._version import MODEL_VERSION, __version__
from ..data.provenance import ROOT, ref, utc_now, write_csv_lf, write_text_lf

# $FCSIM_RESULTS_DIR redirects every write (scripts/reproduce.py re-runs experiments into a temporary folder).
RESULTS = Path(os.environ.get("FCSIM_RESULTS_DIR") or ROOT / "results")


def git_commit() -> dict[str, Any]:
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                             timeout=10).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT,
                                    capture_output=True, text=True, timeout=10).stdout.strip())
        return {"commit": sha or None, "dirty": dirty}
    except Exception:  # noqa: BLE001
        return {"commit": None, "dirty": None}


def _clean(o: Any) -> Any:
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def write_experiment(experiment_id: str, *, title: str, kind: str, question: str, result: dict[str, Any],
                     data: list[str] | None = None, params: dict[str, Any] | None = None,
                     tables: dict[str, pd.DataFrame] | None = None, verdict: str = "",
                     preregistered: bool = False, holdout: dict | None = None, seed: int | None = None,
                     command: str = "") -> Path:
    """Write result.json + CSV tables + qros manifest; update the experiment index."""
    code = git_commit()   # before writing anything: this experiment's own outputs must not mark the tree dirty
    out = RESULTS / experiment_id
    out.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    files = []
    for name, df in (tables or {}).items():
        p = out / f"{name}.csv"
        write_csv_lf(df, p)
        files.append(p.name)
    env = {
        "schema": "fcsim.experiment-result/1",
        "experiment_id": experiment_id, "title": title, "kind": kind, "question": question,
        "preregistered": preregistered, "verdict": verdict, "created_at_utc": started,
        "model_version": MODEL_VERSION, "package_version": __version__, "code": code,
        "data": [ref(d) for d in (data or [])], "params": params or {}, "seed": seed,
        "tables": files, "result": result,
    }
    write_text_lf(out / "result.json", json.dumps(_clean(env), indent=1) + "\n")
    _write_qros_manifest(out, env, command)
    _index(env)
    return out


def _write_qros_manifest(out: Path, env: dict, command: str) -> None:
    metrics = {}
    for k, v in (env["result"].get("headline_metrics") or {}).items():
        if isinstance(v, (int, float)) and np.isfinite(v):
            metrics[k] = float(v)
    man = {
        "schema": "qros.run-manifest/1", "project": "financial-contagion-simulator",
        "experiment": {"name": env["experiment_id"], "family": env["kind"], "model": "fcsim",
                       "model_version": env["model_version"], "tags": [env["kind"]],
                       "notes": env["title"]},
        "code": {"repo": "https://github.com/RasmusCodes/financial-contagion-simulator", "language": "python",
                 "commit": env["code"].get("commit"), "dirty": bool(env["code"].get("dirty")),
                 "command": command, "cwd": "."},
        "params": env["params"], "seed": env["seed"],
        "data": [{"dataset": d["dataset"], "sha256": d["sha256"], "source": d.get("source", ""),
                  "knowledge_time": d.get("retrieved_at_utc", "")} for d in env["data"] if "sha256" in d],
        "results": {"metrics": metrics or {"completed": 1.0}, "meta": {"verdict": env["verdict"]}},
        "artifacts": [{"name": "result", "path": "result.json"}] + [{"name": t, "path": t} for t in env["tables"]],
        "started_at": env["created_at_utc"], "finished_at": utc_now(),
    }
    write_text_lf(out / "qros-run.json", json.dumps(_clean(man), indent=1) + "\n")


def _index(env: dict) -> None:
    idx_path = RESULTS / "experiments.json"
    idx = json.loads(idx_path.read_text(encoding="utf-8")) if idx_path.exists() else {"schema":
                                                                                    "fcsim.experiment-index/1",
                                                                                    "experiments": {}}
    idx["experiments"][env["experiment_id"]] = {
        "title": env["title"], "kind": env["kind"], "question": env["question"], "verdict": env["verdict"],
        "preregistered": env["preregistered"], "created_at_utc": env["created_at_utc"],
        "model_version": env["model_version"], "commit": env["code"].get("commit"),
        "path": f"results/{env['experiment_id']}/result.json",
    }
    idx["updated_at_utc"] = utc_now()
    write_text_lf(idx_path, json.dumps(_clean(idx), indent=1, sort_keys=True) + "\n")
