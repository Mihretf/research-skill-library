# detect.py (v2): score the rows of a numeric CSV with three detectors.
#   svd   - SVD + Marchenko-Pastur edge: finds a SHARED pattern strong enough to beat noise
#   norm  - row length: finds rows far from the centre (anomalies that each go their own way)
#   group - group similarity (truncated power method): finds a small group of rows pointing
#           the same way, even somewhat BELOW the SVD edge. Needs a rough group size (--top).
# Prints one JSON object. Row numbers are the CSV's 0-based data rows.
import argparse
import json
import numpy as np
import pandas as pd
from research_skills.svd_detect import svd_scores, mp_median
from research_skills.norm_detect import norm_scores
from research_skills.group_detect import group_scores

GROUP_MAX_ROWS = 5000   # group builds n x n tables; above this it is too slow / too big


def top(scores, index, k):
    idx = np.argsort(scores)[::-1][:k]
    return [int(index[i]) for i in idx]


def main():
    p = argparse.ArgumentParser(description="Score rows of a numeric CSV for anomalies.")
    p.add_argument("csv")
    p.add_argument("--top", type=int, default=20,
                   help="expected number of anomalies (rough is fine: within about 2x)")
    args = p.parse_args()

    # ---- clean, and record everything that was changed ----
    df = pd.read_csv(args.csv)
    num = df.select_dtypes(include="number")
    dropped_cols = [c for c in df.columns if c not in num.columns]
    missing_rows = [int(i) for i in num.index[num.isna().any(axis=1)]]
    num = num.dropna()
    constant_cols = [c for c in num.columns if num[c].std() == 0]
    num = num.drop(columns=constant_cols)
    X = num.to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    n, d = X.shape
    k_top = min(args.top, n)

    # ---- svd ----
    svd, k = svd_scores(X)
    Xc = X - X.mean(axis=0)
    U, S, _ = np.linalg.svd(Xc, full_matrices=False)
    eig = S**2 / n
    sigma2 = np.median(eig) / mp_median(d / n)
    edge = sigma2 * (1 + np.sqrt(d / n))**2
    edge_ratio = float(eig[0] / edge)
    weak = (U[:, 0] * S[0])**2          # projection on the top direction, even if below the edge

    # ---- norm, with robust z-scores ----
    norm = norm_scores(X)
    med = np.median(norm)
    mad = 1.4826 * np.median(np.abs(norm - med))
    norm_z = (norm - med) / mad

    # ---- group, compared against shuffled data (same columns, no row structure) ----
    group = None
    if n <= GROUP_MAX_ROWS:
        group, quality = group_scores(X, m=k_top)
        rng = np.random.default_rng(0)
        null_q = []
        for _ in range(3):
            Xs = np.column_stack([rng.permutation(col) for col in X.T])
            null_q.append(group_scores(Xs, m=k_top)[1])

    # ---- outputs ----
    lists = {
        "svd": top(svd, num.index, k_top) if k > 0 else [],
        "norm": top(norm, num.index, k_top),
        "group": top(group, num.index, k_top) if group is not None else [],
    }
    flagged_by = {}
    for name, rows in lists.items():
        for r in rows:
            flagged_by.setdefault(r, []).append(name)
    zpos = {int(num.index[i]): i for i in range(n)}

    out = {
        "n_rows_used": n,
        "n_features_used": d,
        "dropped_non_numeric_columns": dropped_cols,
        "dropped_rows_with_missing": missing_rows,
        "dropped_constant_columns": constant_cols,
        "svd_k": k,
        "svd_edge_ratio": round(edge_ratio, 3),
        "svd_note": (f"{k} shared direction(s) above the Marchenko-Pastur edge" if k > 0 else
                     "k=0: no shared pattern strong enough to clear the noise edge. "
                     "This does NOT mean no anomalies."),
        "svd_top_rows": lists["svd"],
        "weak_svd_rows": top(weak, num.index, k_top) if k == 0 else [],
        "norm_top_rows": lists["norm"],
        "norm_z_of_top_rows": {r: round(float(norm_z[zpos[r]]), 2) for r in lists["norm"]},
        "group_m_used": k_top,
        "group_top_rows": lists["group"],
        "group_quality": round(quality, 4) if group is not None else None,
        "group_null_quality_max": round(max(null_q), 4) if group is not None else None,
        "group_skipped": None if group is not None else f"more than {GROUP_MAX_ROWS} rows",
        "flagged_by": {str(r): v for r, v in sorted(flagged_by.items(), key=lambda kv: -len(kv[1]))},
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
