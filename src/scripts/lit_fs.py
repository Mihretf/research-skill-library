"""Phase 2: Fellegi-Sunter evidence scoring (supervised and EM).

  python src/scripts/lit_fs.py build   fit m/u on BUILD, choose thresholds, trade-off figure
  python src/scripts/lit_fs.py test    score TEST once with the saved parameters (locked)

BUILD outputs (results/lit_survey/): fs_params.json, fs_build.json, fs_build.csv,
  fs_build_tradeoff.json; figures/lit/tradeoff_fs_build.png
TEST outputs: method_fs.csv, fs_test.json. The test mode refuses to run twice.
"""
import argparse
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_skills.lit import fs
from research_skills.lit.candidates import get_candidates
from research_skills.lit.fetch import REPO_ROOT, CachedClient
from research_skills.lit.score import row, score, table

DATA = REPO_ROOT / "data" / "lit_bench"
RESULTS = REPO_ROOT / "results" / "lit_survey"
FIGS = REPO_ROOT / "figures" / "lit"
TRUTH = REPO_ROOT.parent / "eval-labels" / "lit_bench_truth.json"
MAX_REAL_RATE = 0.05
METHODS = ("fs_supervised", "fs_em", "fs_em_labelfree")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
COLORS = {"fs_supervised": "#257de0", "fs_em": "#f47230", "v2": "#00b894", "v3": "#f2a600"}


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def load_split(split):
    refs = json.loads((DATA / f"{split}.json").read_text(encoding="utf-8"))
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    return refs, {i: v for i, v in truth.items() if v["split"] == split}


def gather(client, refs):
    """Candidates and comparison vectors for every reference."""
    out = {}
    for r in refs:
        cands = get_candidates(client, r)
        out[r["id"]] = {"cands": cands, "vectors": [fs.compare(r, c) for c in cands]}
    return out


def training_pairs(gathered, truth):
    """Labelled pairs: real claim vs true-DOI candidate = match; any wrong-DOI candidate =
    non-match. A fake's true-record candidate is left out (it is neither)."""
    vectors, labels = [], []
    for i, g in gathered.items():
        t = truth[i]
        true_doi = t["true"]["doi"] if t["true"] else None
        for c, v in zip(g["cands"], g["vectors"]):
            if c["doi"] and c["doi"] == true_doi:
                if t["label"] == "real":
                    vectors.append(v)
                    labels.append(True)
            else:
                vectors.append(v)
                labels.append(False)
    return vectors, labels


def best_rows(gathered, w):
    """Best candidate and score per reference."""
    out = {}
    for i, g in gathered.items():
        s, k = fs.best_candidate(g["vectors"], w)
        c = g["cands"][k] if k is not None else None
        out[i] = {"score": s, "levels": g["vectors"][k] if k is not None else None,
                  "doi": c["doi"] if c else None, "title": c["titles"][0] if c and c["titles"] else None,
                  "years": c["years"] if c else None, "first_authors": c["first_authors"] if c else None,
                  "openalex_id": c["openalex_id"] if c else None}
    return out


def labelfree_cut(params):
    """Posterior 0.5 under the EM model: flag if p*M < (1-p)*U, i.e. score < log((1-p)/p)."""
    return math.log((1 - params["p"]) / params["p"])


def finite(x):
    return x if x != float("-inf") else None


def per_ref_output(refs, best, thresholds):
    out = []
    for r in refs:
        rec = {**r}
        for m in METHODS:
            b = best[m.replace("_labelfree", "")][r["id"]]
            rec[m] = {"score": finite(b["score"]), "flag": b["score"] < thresholds[m]}
        b = best["fs_supervised"][r["id"]]
        rec["best_candidate"] = {k: b[k] for k in ("doi", "title", "years", "first_authors",
                                                  "openalex_id", "levels")}
        out.append(rec)
    return out


def save_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot_tradeoff(curves, chosen, baselines, path):
    fig, ax = plt.subplots(figsize=(7, 4.8), dpi=150)
    ax.axvline(100 * MAX_REAL_RATE, color=INK2, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(100 * MAX_REAL_RATE + 0.6, 3, "5% limit", color=INK2, fontsize=9)
    names = {"fs_supervised": "FS supervised", "fs_em": "FS EM"}
    style = {"fs_supervised": {"lw": 5, "alpha": 0.45, "zorder": 2},   # wide band underneath
             "fs_em": {"lw": 2, "ls": (0, (5, 3)), "zorder": 3}}       # dashed on top
    xy = {}
    for m, pts in curves.items():
        xs = [100 * p["real_flagged"] / p["real_total"] for p in pts]
        ys = [100 * p["fakes_caught"] / p["fakes_total"] for p in pts]
        xy[m] = (xs, ys)
        ax.step(xs, ys, where="post", color=COLORS[m], label=names[m], **style[m])
    picks = {m: (100 * c["real_flagged"] / c["real_total"], 100 * c["fakes_caught"] / c["fakes_total"])
             for m, c in chosen.items()}
    for j, (m, (cx, cy)) in enumerate(picks.items()):
        ax.annotate(f"{names[m]} threshold: {cx:.0f}% real flagged, {cy:.0f}% fakes caught",
                    (cx, cy), xytext=(14, -30 - 16 * j), textcoords="offset points",
                    color=INK, fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": INK2, "lw": 0.8} if j == 0 else None)
        c = chosen[m]
        cx, cy = 100 * c["real_flagged"] / c["real_total"], 100 * c["fakes_caught"] / c["fakes_total"]
        ax.plot(cx, cy, "o", ms=9, color=COLORS[m], mec="white", mew=2, zorder=5)
    for m, b in baselines.items():
        ax.plot(100 * b["real_flag_rate"], 100 * b["all_fakes_rate"], "s", ms=8, color=COLORS[m],
                mec="white", mew=2, zorder=4, label=f"{m} (fixed rule)")
        ax.annotate(m, (100 * b["real_flag_rate"], 100 * b["all_fakes_rate"]),
                    xytext=(6, -12), textcoords="offset points", color=INK, fontsize=9)
    ax.set_xlim(-1, 40)
    ax.set_ylim(0, 104)
    ax.set_xlabel("real papers wrongly flagged (%)", color=INK2)
    ax.set_ylabel("fakes caught (%)", color=INK2)
    ax.set_title("Fellegi-Sunter trade-off on BUILD", color=INK,
                 fontsize=11, loc="left")
    ax.grid(color=GRID, lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def run_build(client):
    refs, truth = load_split("build")
    g = gather(client, refs)
    real_ids = [i for i in truth if truth[i]["label"] == "real"]
    covered = sum(any(c["doi"] == truth[i]["true"]["doi"] for c in g[i]["cands"]) for i in real_ids)

    X, y = training_pairs(g, truth)
    sup = fs.fit_supervised(X, y)
    em = fs.fit_em([v for gi in g.values() for v in gi["vectors"]])
    params = {"fs_supervised": sup, "fs_em": em}
    best = {m: best_rows(g, fs.weights(p)) for m, p in params.items()}

    ids = [r["id"] for r in refs]
    is_fake = [truth[i]["label"] != "real" for i in ids]
    curves, chosen, thresholds = {}, {}, {}
    for m in params:
        scores = [best[m][i]["score"] for i in ids]
        curves[m] = fs.tradeoff(scores, is_fake)
        chosen[m] = fs.choose_threshold(scores, is_fake, MAX_REAL_RATE)
        thresholds[m] = chosen[m]["threshold"]
    thresholds["fs_em_labelfree"] = labelfree_cut(em)

    out = per_ref_output(refs, best, thresholds)
    rows = [row(m, score({o["id"]: o[m]["flag"] for o in out}, truth)) for m in METHODS]
    base = {r["method"]: r for r in csv.DictReader(open(RESULTS / "baselines_build.csv", encoding="utf-8"))}
    base = {m: {k: float(v) for k, v in base[m].items() if k.endswith("rate")} for m in ("v2", "v3")}

    dump(RESULTS / "fs_params.json", {
        "max_real_rate": MAX_REAL_RATE, "thresholds": thresholds,
        "weights": {m: fs.weights(p) for m, p in params.items()},
        "params": params, "n_training_pairs": len(y), "n_match_pairs": sum(y),
        "real_with_true_record_in_candidates": [covered, len(real_ids)]})
    dump(RESULTS / "fs_build.json", out)
    dump(RESULTS / "fs_build_tradeoff.json", curves)
    save_csv(RESULTS / "fs_build.csv", rows)
    plot_tradeoff(curves, chosen, base, FIGS / "tradeoff_fs_build.png")

    print(f"true record among candidates: {covered}/{len(real_ids)} real; "
          f"training pairs {len(y)} ({sum(y)} matches)")
    for m, p in params.items():
        print(f"\n{m} weights log(m/u):")
        for f, lv in fs.weights(p).items():
            print("  ", f, {l: round(x, 2) for l, x in lv.items()})
    print("\nthresholds:", {k: round(v, 3) for k, v in thresholds.items()},
          "| EM p =", round(em["p"], 3), "iterations", em["iterations"])
    print(table(rows))
    print(f"network requests: {client.n_network}")


def run_test(client):
    out_csv = RESULTS / "method_fs.csv"
    if out_csv.exists():
        raise SystemExit(f"{out_csv} exists: TEST is scored once per method. Changing the "
                         "method needs a new test set.")
    cfg = json.loads((RESULTS / "fs_params.json").read_text(encoding="utf-8"))
    refs, truth = load_split("test")
    g = gather(client, refs)
    best = {m: best_rows(g, cfg["weights"][m]) for m in ("fs_supervised", "fs_em")}
    out = per_ref_output(refs, best, cfg["thresholds"])
    rows = [row(m, score({o["id"]: o[m]["flag"] for o in out}, truth)) for m in METHODS]
    dump(RESULTS / "fs_test.json", out)
    save_csv(out_csv, rows)
    print(table(rows))
    print(f"network requests: {client.n_network}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["build", "test"])
    args = p.parse_args()
    client = CachedClient()
    run_build(client) if args.split == "build" else run_test(client)


if __name__ == "__main__":
    main()
