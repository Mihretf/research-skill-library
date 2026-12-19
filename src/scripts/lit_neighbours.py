"""Phase 3: citation neighbours ("a fake has no neighbours").

  python src/scripts/lit_neighbours.py build   counts on BUILD, choose the flag rule
  python src/scripts/lit_neighbours.py test    score TEST once with the saved rule (locked)

Uses the best Fellegi-Sunter candidate saved by lit_fs.py (fs_<split>.json).
BUILD outputs (results/lit_survey/): neighbours_build.json, neighbours_build.csv,
  neighbours_rule.json. TEST outputs: method_neighbours.csv, neighbours_test.json,
  figures/lit/neighbours_by_type.png (link counts per type, both halves).
"""
import argparse
import csv
import json
import random
from datetime import date

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_skills.lit import neighbours as nb
from research_skills.lit.fetch import REPO_ROOT, CachedClient
from research_skills.lit.score import FAKE_TYPES, row, score, table

RESULTS = REPO_ROOT / "results" / "lit_survey"
FIGS = REPO_ROOT / "figures" / "lit"
TRUTH = REPO_ROOT.parent / "eval-labels" / "lit_bench_truth.json"
TODAY = date(2026, 12, 19)
MAX_REAL_RATE = 0.05
LINKS_GRID = [-1, 0, 1, 2, 3, 5]          # -1 = never flag on links
CITED_GRID = [0, 1, 2, 5, 10, 20, 50, 100, 10 ** 9]
VERSIONS = ("raw", "gated")
METHOD = {"raw": "neighbours", "gated": "neighbours_title_gated"}
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e6e6e6", "#257de0"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load(split):
    fs_out = json.loads((RESULTS / f"fs_{split}.json").read_text(encoding="utf-8"))
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    return fs_out, {i: v for i, v in truth.items() if v["split"] == split}


def measure(client, fs_out):
    """Per reference and version: record, link counts, citations, recency."""
    best = {o["id"]: o["best_candidate"] if o["best_candidate"]["doi"] or o["best_candidate"]["openalex_id"]
            else None for o in fs_out}
    raw_records = {i: nb.resolve_record(client, b) for i, b in best.items()}
    records = {"raw": raw_records,
               "gated": {i: (raw_records[i] if nb.gate(best[i]) else None) for i in best}}
    rows = {}
    for v in VERSIONS:
        links = nb.count_links(client, records[v])
        rows[v] = {i: {**links[i],
                       "openalex_id": rec["openalex_id"] if rec else None,
                       "cited_by": rec["cited_by_count"] if rec else 0,
                       "recent": nb.is_recent(rec, TODAY)}
                   for i, rec in records[v].items()}
    return rows


def apply(rows, rule):
    return {i: nb.flag(r["total"], r["cited_by"], r["recent"], rule["max_links"], rule["max_cited"])
            for i, r in rows.items()}


def summary(rows, truth):
    """Link counts per type: share with >= 1 link, mean outgoing/incoming/total."""
    out = []
    for t in ("real",) + FAKE_TYPES:
        ids = [i for i in rows if truth[i]["label"] == t]
        n = len(ids)
        mean = lambda k: round(sum(rows[i][k] for i in ids) / n, 2)
        out.append({"type": t, "n": n, "with_any_link": sum(rows[i]["total"] > 0 for i in ids),
                    "mean_outgoing": mean("outgoing"), "mean_incoming": mean("incoming"),
                    "mean_total": mean("total"), "recent": sum(rows[i]["recent"] for i in ids)})
    return out


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_by_type(halves, path):
    """Strip plot of raw in-list link totals per type, one panel per half."""
    types = ("real",) + FAKE_TYPES
    fig, axes = plt.subplots(1, len(halves), figsize=(9, 4.2), dpi=150, sharey=True)
    rng = random.Random(0)
    for ax, (name, rows, truth) in zip(axes, halves):
        for x, t in enumerate(types):
            vals = [rows[i]["total"] for i in rows if truth[i]["label"] == t]
            xs = [x + rng.uniform(-0.22, 0.22) for _ in vals]
            ax.scatter(xs, vals, s=22, color=BLUE, alpha=0.55, edgecolors="white", linewidths=0.6, zorder=3)
        ticks = []
        for t in types:
            vals = [rows[i]["total"] for i in rows if truth[i]["label"] == t]
            share = sum(v > 0 for v in vals) / len(vals)
            ticks.append(f"{t.replace('_', '-')}\n{100 * share:.0f}% linked\nn={len(vals)}")
        ax.set_xticks(range(len(types)), ticks, fontsize=8)
        ax.set_title(f"{name}", color=INK, fontsize=10, loc="left")
        ax.grid(axis="y", color=GRID, lw=0.8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2)
        ax.set_ylim(bottom=-0.8)
    axes[0].set_ylabel("links to other papers in the list\n(best candidate, cites + cited by)", color=INK2)
    fig.suptitle("Citation neighbours per reference type (raw best candidate)", color=INK,
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def run_build(client):
    fs_out, truth = load("build")
    rows = measure(client, fs_out)
    ids = list(rows["raw"])
    is_fake = [truth[i]["label"] != "real" for i in ids]
    rules, table_rows, summ = {}, [], {}
    for v in VERSIONS:
        rules[v] = nb.choose_rule([rows[v][i] for i in ids], is_fake, LINKS_GRID, CITED_GRID, MAX_REAL_RATE)
        table_rows.append(row(METHOD[v], score(apply(rows[v], rules[v]), truth)))
        summ[v] = summary(rows[v], truth)
    dump(RESULTS / "neighbours_rule.json", {"max_real_rate": MAX_REAL_RATE, "today": TODAY.isoformat(),
                                            "rules": rules, "link_summary_build": summ})
    dump(RESULTS / "neighbours_build.json", rows)
    save_csv(RESULTS / "neighbours_build.csv", table_rows)
    for v in VERSIONS:
        print(f"\n{v}: rule {rules[v]}")
        for s in summ[v]:
            print("  ", s)
    print(table(table_rows))
    print(f"network requests: {client.n_network}")


def run_test(client):
    out_csv = RESULTS / "method_neighbours.csv"
    if out_csv.exists():
        raise SystemExit(f"{out_csv} exists: TEST is scored once per method.")
    cfg = json.loads((RESULTS / "neighbours_rule.json").read_text(encoding="utf-8"))
    fs_out, truth = load("test")
    rows = measure(client, fs_out)
    table_rows = [row(METHOD[v], score(apply(rows[v], cfg["rules"][v]), truth)) for v in VERSIONS]
    dump(RESULTS / "neighbours_test.json", rows)
    save_csv(out_csv, table_rows)
    b_rows = json.loads((RESULTS / "neighbours_build.json").read_text(encoding="utf-8"))
    b_fs, b_truth = load("build")
    plot_by_type([("BUILD", b_rows["raw"], b_truth), ("TEST", rows["raw"], truth)],
                 FIGS / "neighbours_by_type.png")
    for v in VERSIONS:
        print(v, summary(rows[v], truth))
    print(table(table_rows))
    print(f"network requests: {client.n_network}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["build", "test"])
    args = p.parse_args()
    client = CachedClient()
    run_build(client) if args.split == "build" else run_test(client)


if __name__ == "__main__":
    main()
