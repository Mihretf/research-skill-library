import argparse
import json
import numpy as np
import pandas as pd
from research_skills.svd_detect import svd_scores
from research_skills.norm_detect import norm_scores


def main():
    p = argparse.ArgumentParser(description="Score rows of a numeric CSV for anomalies.")
    p.add_argument("csv")
    p.add_argument("--top", type=int, default=20)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    num = df.select_dtypes(include="number")
    dropped = [c for c in df.columns if c not in num.columns]
    num = num.dropna()
    X = num.to_numpy(dtype=float)
    X = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-12)

    svd, k = svd_scores(X)
    norm = norm_scores(X)

    def top(scores):
        idx = np.argsort(scores)[::-1][: args.top]
        return [int(num.index[i]) for i in idx]

    out = {
        "n_rows": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "dropped_non_numeric": dropped,
        "svd_k": k,
        "svd_note": "k=0: no shared pattern above the noise edge" if k == 0
                    else f"{k} shared direction(s) above the Marchenko-Pastur edge",
        "svd_top_rows": top(svd) if k > 0 else [],
        "norm_top_rows": top(norm),
        "overlap": sorted(set(top(svd)) & set(top(norm))) if k > 0 else [],
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()