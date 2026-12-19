# src/scripts/random_gaps.py
# Random gaps on real data: blank out a random 1% of cells (no targeting of anomalies)
# and compare three versions with the svd, norm and group (true m) detectors:
#   alone  - what detect.py does: drop every row with a gap, drop constant columns, standardize
#   filled - fill each gap with its column median, then the same
#   clean  - no gaps
# caught = true anomalies among the top m rows that were scored, out of ALL m anomalies
# (an anomaly that was dropped counts as missed). group is given the true m (all anomalies).
# auc_kept = AUC over the rows that were scored; auc_all = AUC over every row, with dropped
# rows given the lowest score.
# Output: results/eval_v3/random_gaps/scripts.csv
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from research_skills.real_data import load_adbench
from research_skills.svd_detect import svd_scores
from research_skills.norm_detect import norm_scores
from research_skills.group_detect import group_scores

FRACTION = 0.01
SEEDS = (0, 1, 2)
OUT = Path("results/eval_v3/random_gaps")


def blank(X, seed, fraction=FRACTION):
    rng = np.random.default_rng(seed)
    Xg = X.copy()
    Xg[rng.random(X.shape) < fraction] = np.nan
    return Xg


def prepare(X):
    # detect.py's cleaning: constant columns out, then standardize
    X = X[:, X.std(axis=0) > 0]
    return (X - X.mean(axis=0)) / X.std(axis=0)


def score_all(X, y, kept, m):
    Xp = prepare(X[kept])
    out = {}
    detectors = {"svd": lambda Z: svd_scores(Z)[0], "norm": norm_scores,
                 "group": lambda Z: group_scores(Z, m=m)[0]}
    for name, f in detectors.items():
        s = f(Xp)
        top = np.argsort(s)[::-1][:m]
        caught = int(y[kept][top].sum())
        full = np.full(len(y), s.min() - 1.0)
        full[kept] = s
        out[name] = {"caught": caught, "caught_frac": caught / m,
                     "auc_kept": roc_auc_score(y[kept], s) if 0 < y[kept].sum() < kept.sum() else np.nan,
                     "auc_all": roc_auc_score(y, full)}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ["musk", "optdigits"]:
        X, y = load_adbench(name)
        n, d = X.shape
        m = int(y.sum())
        print(f"{name}: {n} x {d}, {m} anomalies; predicted share of rows with a gap "
              f"{1 - (1 - FRACTION) ** d:.1%}", flush=True)
        versions = [("clean", None, X, np.ones(n, bool))]
        for seed in SEEDS:
            Xg = blank(X, seed)
            has_gap = np.isnan(Xg).any(axis=1)
            versions.append(("alone", seed, Xg, ~has_gap))
            med = np.nanmedian(Xg, axis=0)
            Xf = np.where(np.isnan(Xg), med, Xg)
            versions.append(("filled", seed, Xf, np.ones(n, bool)))
        for version, seed, Xv, kept in versions:
            res = score_all(Xv, y, kept, m)
            for det, r in res.items():
                rows.append({"dataset": name, "version": version, "seed": seed, "detector": det,
                             "n": n, "d": d, "m": m, "rows_kept": int(kept.sum()),
                             "share_rows_dropped": round(1 - kept.mean(), 4),
                             "anomalies_kept": int(y[kept].sum()), **r})
            print(f"  {version:6s} seed={seed} rows_kept={kept.sum()} anomalies_kept={y[kept].sum()} "
                  + "  ".join(f"{k} {v['caught']}/{m} auc {v['auc_all']:.3f}" for k, v in res.items()),
                  flush=True)
    pd.DataFrame(rows).to_csv(OUT / "scripts.csv", index=False)
    print("saved", OUT / "scripts.csv")


if __name__ == "__main__":
    main()
