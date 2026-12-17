# scripts/run_real.py
# Run every detector on three ADBench real datasets and compare them.
#
# Datasets (see research_skills/real_data.py):
#   optdigits  full, 5216 x 64, 150 anomalies
#   musk       full, 3062 x 166, 97 anomalies
#   fraud      SUBSAMPLE: all 492 frauds + 5,000 normal rows drawn at random
#              (numpy default_rng(0), without replacement), 5492 x 29. The full
#              284,807 rows would need n x n tables in the group detector (far too
#              big), and the subsample keeps the runs comparable in size. Note the
#              anomaly rate rises from 0.17% to 9.0%.
#
# Preprocessing, the same for every detector: drop constant columns, then
# standardise each column (mean 0, sd 1). The SVD detectors assume noise of equal
# size in every column, which only makes sense after standardising.
#
# Detectors: svd (top-k projection), svd_residual (distance from the top-k
# subspace), norm, group (m = true anomaly count, the same advantage it gets in
# README 3.4), group_residual (group after projecting out the top-k directions),
# group_isolated (group chosen by tightness minus closeness to outside rows), ae (autoencoder reconstruction error, default settings).
# Metrics: evaluate() -> precision@m with m = true anomaly count, and ROC AUC.
#
# Output: results/real_data.csv, figures/real_data.png
# Run from research-skills/:  python src/scripts/run_real.py
import time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from research_skills.real_data import load_adbench
from research_skills.svd_detect import svd_scores, svd_residual_scores
from research_skills.norm_detect import norm_scores
from research_skills.group_detect import group_scores, group_residual_scores, group_isolated_scores
from research_skills.ae_detect import ae_scores
from research_skills.evaluate import evaluate

REPO = Path(__file__).resolve().parents[2]
FRAUD_NORMALS, FRAUD_SEED = 5000, 0


def load(name):
    X, y = load_adbench(name)
    if name == "fraud":
        rng = np.random.default_rng(FRAUD_SEED)
        normal = rng.choice(np.flatnonzero(y == 0), FRAUD_NORMALS, replace=False)
        keep = np.sort(np.concatenate([np.flatnonzero(y == 1), normal]))
        X, y = X[keep], y[keep]
    X = X[:, X.std(axis=0) > 0]                              # drop constant columns
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


def main():
    rows = []
    for name in ["optdigits", "musk", "fraud"]:
        X, y = load(name)
        m = int(y.sum())
        print(f"{name}: {X.shape[0]} x {X.shape[1]}, {m} anomalies ({y.mean():.1%})", flush=True)
        k_box = {}

        def svd(X):
            s, k_box["k"] = svd_scores(X)
            return s

        detectors = {
            "svd": svd,
            "svd_residual": lambda X: svd_residual_scores(X)[0],
            "norm": norm_scores,
            "group": lambda X: group_scores(X, m=m)[0],
            "group_residual": lambda X: group_residual_scores(X, m=m)[0],
            "group_isolated": lambda X: group_isolated_scores(X, m=m)[0],
            "ae": ae_scores,
        }
        for det, fn in detectors.items():
            t0 = time.time()
            r = evaluate(fn(X), y)
            secs = time.time() - t0
            rows.append({"dataset": name, "n": X.shape[0], "d": X.shape[1], "n_anomalies": m,
                         "detector": det, "precision_at_m": r["precision_at_m"], "auc": r["auc"],
                         "hits": r["hits"], "seconds": round(secs, 1)})
            print(f"  {det:13s} p@m {r['precision_at_m']:.2f}  auc {r['auc']:.3f}  ({secs:.0f}s)", flush=True)
        print(f"  svd k (directions above the MP edge): {k_box['k']}", flush=True)
        for r in rows[-len(detectors):]:
            r["svd_k"] = k_box["k"]                          # a property of the dataset

    df = pd.DataFrame(rows)
    (REPO / "results").mkdir(exist_ok=True)
    df.to_csv(REPO / "results" / "real_data.csv", index=False)
    plot(df, REPO / "figures" / "real_data.png")


def plot(df, out):
    # Grouped bars: AUC per detector, grouped by dataset. Colours are the first
    # five validated categorical slots (dataviz default palette, light mode) in a
    # fixed order; values are printed above each bar in text colour.
    dets = ["svd", "svd_residual", "norm", "group", "group_residual", "group_isolated", "ae"]
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#6a4ce2", "#008a17"]  # ae keeps its v2 colour
    datasets = list(dict.fromkeys(df["dataset"]))
    width = 0.115
    x = np.arange(len(datasets))
    fig, ax = plt.subplots(figsize=(12, 4.8))
    for i, (det, c) in enumerate(zip(dets, colors)):
        vals = [df.query("dataset == @d and detector == @det")["auc"].iloc[0] for d in datasets]
        pos = x + (i - (len(dets) - 1) / 2) * width
        ax.bar(pos, vals, width, color=c, label=det, edgecolor="white", linewidth=2)
        for p, v in zip(pos, vals):
            ax.text(p, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=7, color="#333333")
    ax.axhline(0.5, color="#9c9c9c", linewidth=1, linestyle="--")
    ax.text(x[0] - 0.48, 0.51, "chance", fontsize=8, color="#666666", ha="left")
    ax.set_xticks(x, [f"{d}\n(n={df.query('dataset == @d')['n'].iloc[0]})" for d in datasets])
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("ROC AUC")
    ax.set_title("Detectors on real ADBench data (fraud: all frauds + 5,000 normal rows)")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(dets), frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    out.parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
