# scripts/diagnose_group_real.py
# Why does group (and group_residual) fail on real data? For each dataset compare
#   - how tight the TRUE anomalies are (mean cosine similarity among them) with
#     the tightest group of the same size that the search finds, both on the
#     standardised data X and on the residual R (top-k MP directions removed);
#   - what share of the anomalies' energy (squared length, centred) lies in the
#     top-k directions, i.e. what projecting them out throws away.
# Output: results/group_real_diagnosis.csv
# Run from research-skills/:  python src/scripts/diagnose_group_real.py
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_real import load, REPO                    # same datasets and preprocessing
from research_skills.svd_detect import svd_residual_matrix
from research_skills.group_detect import group_scores


def tightness(M, idx):
    Mc = M - M.mean(axis=0)
    Mn = Mc / np.linalg.norm(Mc, axis=1, keepdims=True)
    G = Mn[idx] @ Mn[idx].T
    return (G.sum() - np.trace(G)) / (len(idx) * (len(idx) - 1))


rows = []
for name in ["optdigits", "musk", "fraud"]:
    X, y = load(name)
    a = np.flatnonzero(y)
    R, k = svd_residual_matrix(X)
    Xc = X - X.mean(axis=0)
    rows.append({
        "dataset": name, "m": len(a), "svd_k": k,
        "anomaly_tightness_X": tightness(X, a),
        "best_group_quality_X": group_scores(X, m=len(a))[1],
        "anomaly_tightness_resid": tightness(R, a),
        "best_group_quality_resid": group_scores(R, m=len(a))[1],
        "anomaly_energy_in_topk": 1 - (R[a] ** 2).sum() / (Xc[a] ** 2).sum(),
    })
    print(rows[-1], flush=True)

pd.DataFrame(rows).round(3).to_csv(REPO / "results" / "group_real_diagnosis.csv", index=False)
