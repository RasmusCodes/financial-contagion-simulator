"""Copy the browser terminal (web/, without the tests) into the website as apps/contagion-simulator/.

Every relative module import, the worker URL and the stylesheet/script tags get ?v=<content hash>, and app.js
passes the same tag to its data requests, so a browser never mixes cached files from an older version with new ones.
Files this script wrote last time but no longer produces are removed (tracked in .website-sync.json at the
repository root, git-ignored); nothing else in the destination is touched.

    python scripts/sync_website.py [--dest ../website/apps/contagion-simulator]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
DEFAULT_DEST = ROOT.parent / "website" / "apps" / "contagion-simulator"
SKIP_DIRS = {"test"}
IMPORT = re.compile(r'''(from\s+["'])(\.{1,2}/[^"'?]+\.js)(["'])''')
WORKER = re.compile(r'''(new\s+URL\(\s*["'])(\.{1,2}/[^"'?]+\.js)(["'])''')
TAGS = re.compile(r'''((?:href|src)=["'](?:css/terminal\.css|js/app\.js))(?:\?v=[^"']*)?(["'])''')
PRIVATE = [re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),          # e-mail addresses
           re.compile(r"\(\d{3}\)\s?\d{3}-\d{4}|\b\d{3}[-.]\d{3}[-.]\d{4}\b")]    # US phone numbers


def files() -> list[Path]:
    return sorted(p for p in WEB.rglob("*") if p.is_file() and p.relative_to(WEB).parts[0] not in SKIP_DIRS)


def stamp(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in paths:
        h.update(p.relative_to(WEB).as_posix().encode() + b"\0" + p.read_bytes())
    return h.hexdigest()[:10]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", type=Path, default=DEFAULT_DEST)
    a = ap.parse_args()
    src = files()
    v = stamp(src)
    dest = a.dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    findings = []
    written = []
    for p in src:
        rel = p.relative_to(WEB).as_posix()
        data = p.read_bytes()
        if p.suffix in (".js", ".html", ".css", ".json"):
            text = data.decode("utf-8")
            if p.suffix == ".js":
                text = IMPORT.sub(rf"\g<1>\g<2>?v={v}\g<3>", text)
                text = WORKER.sub(rf"\g<1>\g<2>?v={v}\g<3>", text)
            elif p.suffix == ".html":
                text = TAGS.sub(rf"\g<1>?v={v}\g<2>", text)
            for rx in PRIVATE:
                for m in rx.finditer(text):
                    findings.append(f"{rel}: {m.group(0)}")
            data = text.encode("utf-8")
        out = dest / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists() or out.read_bytes() != data:
            out.write_bytes(data)
        written.append(rel)
    man = ROOT / ".website-sync.json"   # kept here (git-ignored) so it never ships with the site
    prev = json.loads(man.read_text(encoding="utf-8")) if man.exists() else {}
    old = set(prev.get("files", [])) if prev.get("dest") == str(dest) else set()
    for rel in sorted(old - set(written)):
        stale = dest / rel
        if stale.is_file():
            stale.unlink()
            print("removed stale", rel)
    man.write_text(json.dumps({"dest": str(dest), "version": v, "files": written}, indent=1) + "\n", encoding="utf-8")
    print(f"synced {len(written)} files to {dest} (v={v})")
    if findings:
        print("PRIVACY SCAN: review these before publishing:")
        for f in findings[:50]:
            print("  ", f)


if __name__ == "__main__":
    main()
