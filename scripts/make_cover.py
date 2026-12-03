"""Cover image for the website: the BIS cross-border bank network after the US banking system fails (simulation).

    python scripts/make_cover.py [--out ../website/content/media/contagion-simulator/cover.png]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from fcsim.networks.payload import Catalog, simulate  # noqa: E402

BG, INK, MUTED, EDGE = "#fbfbf9", "#0b0b0b", "#6b6963", "#b9b5aa"
SEQ = LinearSegmentedColormap.from_list("loss", ["#e3efea", "#7fb8a6", "#14594b"])   # one hue, light -> dark
CRIT = "#b3261e"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT.parent / "website" / "content" / "media" / "contagion-simulator" / "cover.png")
    a = ap.parse_args()
    ln = Catalog().load("bis-banks")
    p = ln.payload
    res = simulate(ln, [{"type": "bank_failure", "targets": ["US"]}])
    out = {n["id"]: n for n in res["nodes"]}
    nodes = p["nodes"]
    xy = np.array([[n["x"], 1 - n["y"]] for n in nodes])
    ta = np.array([float((n.get("attrs") or {}).get("total_assets") or 0) for n in nodes])
    size = 120 + 1600 * np.sqrt(ta / ta.max())

    fig, ax = plt.subplots(figsize=(16, 9), dpi=100)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    amounts = np.array([e.get("amount") or 0 for e in p["edges"]], float)
    top = amounts.max()
    us = next(k for k, n in enumerate(nodes) if n["id"] == "US")
    for e, amt in sorted(zip(p["edges"], amounts), key=lambda t: t[1]):
        s, t = e["s"], e["t"]
        w = 0.3 + 4.5 * np.sqrt(amt / top)
        to_us = t == us
        ax.annotate("", xy=xy[t], xytext=xy[s], arrowprops=dict(
            arrowstyle="-", lw=w, color=CRIT if to_us else EDGE, alpha=0.55 if to_us else 0.35,
            shrinkA=6, shrinkB=6, connectionstyle="arc3,rad=0.12"), zorder=1)
    loss = np.array([(out.get(n["id"]) or {}).get("equity_lost_pct") or 0.0 for n in nodes])
    defaulted = np.array([bool((out.get(n["id"]) or {}).get("defaulted")) for n in nodes])
    vmax = max(0.3, float(np.nanmax(np.where(defaulted, 0, loss))))
    for k in range(len(nodes)):
        if defaulted[k]:
            ax.scatter(*xy[k], s=size[k], color=CRIT, edgecolor=BG, linewidth=2.5, zorder=3)
            ax.scatter(*xy[k], s=size[k] * 0.28, marker="x", color=BG, linewidth=2.5, zorder=4)
        else:
            ax.scatter(*xy[k], s=size[k], color=SEQ(min(loss[k] / vmax, 1.0)), edgecolor=BG, linewidth=2.5, zorder=3)
    order = np.argsort(-ta)
    for k in list(order[:14]) + [int(i) for i in np.flatnonzero(defaulted)]:
        name = nodes[k]["name"].replace(" banks", "")
        lab = name + ((" (fails)" if k == us else " (defaults)") if defaulted[k] else f"  {loss[k] * 100:.0f}%")
        ax.annotate(lab, xy[k], xytext=(0, -np.sqrt(size[k]) / 2 - 9), textcoords="offset points", ha="center",
                    va="top", fontsize=12.5, color=INK if defaulted[k] or loss[k] > 0.05 else MUTED, zorder=5)
    ax.set_xlim(-0.04, 1.04)
    ax.set_ylim(-0.08, 1.06)
    ax.axis("off")
    s = res["system"]
    fig.text(0.04, 0.95, "If the US banking system failed: losses through cross-border bank claims", fontsize=21,
             fontweight="bold", color=INK, ha="left", va="top")
    fig.text(0.04, 0.905, f"Simulation on BIS banking statistics, {p['as_of']}: creditors lose 60% of their claims on a failed "
             "system.\nShade: share of own capital lost. Red lines: claims on US banks.",
             fontsize=13.5, color=MUTED, ha="left", va="top", linespacing=1.5)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.83, bottom=0.02)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=100, facecolor=BG)
    print("wrote", a.out, "| defaults", s["n_defaults"], "| equity lost", round(s["equity_loss_pct"] * 100, 1), "%")


if __name__ == "__main__":
    main()
