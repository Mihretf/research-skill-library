"""Phase 4: combine FS score and neighbour links (logistic regression), final TEST table.

  python src/scripts/lit_combined.py

Fits on BUILD (fs_build.json, neighbours_build.json), chooses the threshold on
BUILD, scores TEST once (refuses if combined_test.json exists), then gathers the
saved TEST scores of every method into results/lit_survey/final_test.csv and
figures/lit/methods_test.png.
"""
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from research_skills.lit import combine, fs
from research_skills.lit.fetch import REPO_ROOT
from research_skills.lit.score import FAKE_TYPES, row, score, table

RESULTS = REPO_ROOT / "results" / "lit_survey"
FIGS = REPO_ROOT / "figures" / "lit"
TRUTH = REPO_ROOT.parent / "eval-labels" / "lit_bench_truth.json"
MAX_REAL_RATE = 0.05
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
TYPE_COLORS = {"wrong_year": "#257de0", "wrong_author": "#f47230", "invented": "#00b894"}
REAL_COLOR = "#6a4ce2"
ORDER = [("v2", "v2 (title search)"), ("v3", "v3 (title + author)"),
         ("fs_supervised", "FS supervised"), ("fs_em", "FS EM"),
         ("fs_em_labelfree", "FS EM, label-free cut"),
         ("neighbours", "neighbours"), ("neighbours_title_gated", "neighbours, title-gated"),
         ("combined", "combined (FS + links)")]


def jload(name):
    return json.loads((RESULTS / name).read_text(encoding="utf-8"))


def truth_for(split):
    t = json.loads(TRUTH.read_text(encoding="utf-8"))
    return {i: v for i, v in t.items() if v["split"] == split}


def features(split, floor=None):
    fs_out = jload(f"fs_{split}.json")
    links = jload(f"neighbours_{split}.json")["raw"]
    ids = [o["id"] for o in fs_out]
    scores = [o["fs_supervised"]["score"] for o in fs_out]
    scores = [float("-inf") if s is None else s for s in scores]
    floor = combine.floor_from(scores) if floor is None else floor
    X = combine.feature_matrix(scores, [links[i]["total"] for i in ids], floor)
    return ids, X, floor


def read_rows(name):
    with (RESULTS / name).open(encoding="utf-8") as f:
        return {r["method"]: r for r in csv.DictReader(f)}


def as_number(v):
    try:
        f = float(v)
        return int(f) if f.is_integer() else f
    except (TypeError, ValueError):
        return v


def plot_methods(rows, path):
    labels = [lab for key, lab in ORDER if key in rows]
    keys = [key for key, _ in ORDER if key in rows]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.8), dpi=150, sharey=True,
                                   gridspec_kw={"width_ratios": [3, 1.4]})
    h = 0.26
    for k, t in enumerate(FAKE_TYPES):
        ys = [i + (k - 1) * h for i in range(len(keys))]
        vals = [100 * rows[m][f"{t}_rate"] for m in keys]
        ax1.barh(ys, vals, height=h - 0.04, color=TYPE_COLORS[t], label=t.replace("_", "-"))
    reals = [100 * rows[m]["real_flag_rate"] for m in keys]
    ax2.barh(range(len(keys)), reals, height=0.5, color=REAL_COLOR)
    for i, m in enumerate(keys):
        ax2.text(reals[i] + 0.6, i, f"{rows[m]['real_flagged']}/{rows[m]['real_total']}",
                 va="center", color=INK, fontsize=8)
    ax1.set_yticks(range(len(keys)), labels, color=INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 105)
    ax1.set_xlabel("fakes caught (%)", color=INK2)
    ax2.set_xlim(0, max(30, max(reals) * 1.3))
    ax2.set_xlabel("real papers wrongly flagged (%)", color=INK2)
    ax2.axvline(100 * MAX_REAL_RATE, color=INK2, lw=1, ls=(0, (4, 3)))
    for ax in (ax1, ax2):
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.tick_params(colors=INK2)
    ax1.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=3, fontsize=8)
    fig.suptitle("All methods on the locked TEST half (137 references, scored once each)",
                 color=INK, fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main():
    if (RESULTS / "combined_test.json").exists():
        raise SystemExit("combined_test.json exists: TEST is scored once per method.")
    b_truth, t_truth = truth_for("build"), truth_for("test")

    b_ids, Xb, floor = features("build")
    yb = [b_truth[i]["label"] != "real" for i in b_ids]
    model = combine.fit(Xb, yb)
    pb = combine.p_fake(model, Xb)
    chosen = fs.choose_threshold([-p for p in pb], yb, MAX_REAL_RATE)   # flag if -p < t
    b_flags = {i: -p < chosen["threshold"] for i, p in zip(b_ids, pb)}
    b_row = row("combined", score(b_flags, b_truth))

    t_ids, Xt, _ = features("test", floor)
    pt = combine.p_fake(model, Xt)
    t_flags = {i: bool(-p < chosen["threshold"]) for i, p in zip(t_ids, pt)}
    t_row = row("combined", score(t_flags, t_truth))

    info = {"standardized_coefs": combine.standardized_coefs(model),
            "intercept": float(model[-1].intercept_[0]), "fs_floor": floor,
            "p_fake_threshold": -chosen["threshold"], "build_choice": chosen}
    (RESULTS / "combined_params.json").write_text(json.dumps(info, indent=2, default=lambda o: o.item()), encoding="utf-8")
    (RESULTS / "combined_test.json").write_text(json.dumps(
        [{"id": i, "p_fake": round(float(p), 4), "flag": t_flags[i]} for i, p in zip(t_ids, pt)],
        indent=2), encoding="utf-8")
    with (RESULTS / "combined_build.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(b_row))
        w.writeheader()
        w.writerow(b_row)

    rows = {}
    for name in ("baselines_test.csv", "method_fs.csv", "method_neighbours.csv"):
        rows.update({m: {k: as_number(v) for k, v in r.items()} for m, r in read_rows(name).items()})
    rows["combined"] = t_row
    final = [rows[k] for k, _ in ORDER if k in rows]
    with (RESULTS / "final_test.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(t_row))
        w.writeheader()
        w.writerows(final)
    plot_methods(rows, FIGS / "methods_test.png")

    print("combined params:", json.dumps(info["standardized_coefs"]),
          "| P(fake) threshold", round(info["p_fake_threshold"], 4))
    print("BUILD:\n" + table([b_row]))
    print("TEST (final):\n" + table(final))


if __name__ == "__main__":
    main()
