"""Industrial-network research: systemic importance (RQ1) and missing-link sensitivity (RQ5)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fcsim.research import industrial as ind  # noqa: E402
from fcsim.research.common import write_experiment  # noqa: E402


def main() -> None:
    nets = ind.load_networks()
    sysimp = ind.systemic(nets)
    lines = []
    for nid, r in sysimp.items():
        t = r["top"][:3]
        lines.append(f"{r['title']}: " + (", ".join(f"{x['name']} ({x['impact'] * 100:.1f}%)" for x in t) if t else "no default moves others")
                     + f"; rank stability tau {r['rank_stability']:.2f}")
        print(lines[-1])
    rows = [{"network": nid, **{k: v for k, v in r.items() if k != "top"}} for nid, r in sysimp.items()]
    tops = [{"network": nid, "rank": k + 1, **x} for nid, r in sysimp.items() for k, x in enumerate(r["top"])]
    summary = ("Impact of a single node's default on everyone else's equity, under base parameters, with the mean Kendall "
               "tau of the ranking across a 24-point grid of undisclosed parameters. " + " | ".join(lines))
    write_experiment("FCS-I-industrial-systemic", title="Who is systemically important in the industrial networks?",
                     kind="descriptive", question="Which companies' defaults cause the largest losses to others, and is the "
                     "ranking robust to parameters the filings do not disclose?",
                     result={"networks": sysimp, "summary_text": summary,
                             "headline_metrics": {f"{k}_rank_stability": v["rank_stability"] for k, v in sysimp.items()}},
                     verdict="descriptive", params={"grid": ind.GRID}, tables={"networks": pd.DataFrame(rows), "top_nodes": pd.DataFrame(tops)},
                     data=["curated_relationships", "sec_evidence_summary"], command="python scripts/run_industrial_research.py")
    miss = ind.missing_links(nets)
    cov = ind.revere_coverage(nets)
    mrows = []
    for nid, r in miss.items():
        for d in r["deletion"]:
            mrows.append({"network": nid, "edges": r["edges"], "verified_edges": r["verified_edges"],
                          "tau_verified_vs_all": r["tau_verified_vs_all"], **d})
        print(nid, r["edges"], r["verified_edges"], round(r["tau_verified_vs_all"], 3), [round(d["mean_tau"], 2) for d in r["deletion"]])
    mdf = pd.DataFrame(mrows)
    d30 = mdf[mdf["fraction"] == 0.3]
    txt = (f"Dropping every link that is not a named filing or official statistic (unnamed customers, derived allocations) "
           f"leaves rankings with Kendall tau {pd.Series([r['tau_verified_vs_all'] for r in miss.values()]).median():.2f} (median "
           f"over networks). Deleting 30% of links at random: mean tau {d30['mean_tau'].median():.2f}, top-5 overlap "
           f"{d30['mean_top5_overlap'].median() * 100:.0f}%, total impact {d30['mean_total_impact_ratio'].median() * 100:.0f}% of the full network's.")
    if cov and "captured" in cov:
        txt += (f" Against FactSet Revere (WRDS, aggregate counts only): the filings capture {cov['captured']} of "
                f"{cov['revere_links_among_universe']} Revere supplier-customer links among the same companies "
                f"({cov['share_of_revere_captured'] * 100:.0f}%).")
    print(txt)
    write_experiment("FCS-I-industrial-missing-links", title="How much do missing relationships change the conclusions?",
                     kind="descriptive", question="Do systemic-importance rankings survive dropping unverified links, random "
                     "deletion of links, and how complete are filing-based networks?",
                     result={"networks": miss, "revere_coverage": cov, "summary_text": txt,
                             "headline_metrics": {"median_tau_verified_vs_all": float(pd.Series([r['tau_verified_vs_all'] for r in miss.values()]).median())}},
                     verdict="descriptive", params={"fractions": [0.1, 0.2, 0.3, 0.5], "draws": 100},
                     tables={"deletion": mdf}, data=["curated_relationships"] + (["wrds_revere_universe_links_current"] if cov and "captured" in cov else []),
                     command="python scripts/run_industrial_research.py")


if __name__ == "__main__":
    main()
