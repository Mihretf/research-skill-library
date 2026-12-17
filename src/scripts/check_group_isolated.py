# scripts/check_group_isolated.py
# Robustness checks for group_isolated on real data (run_real.py gives it the
# true anomaly count m, and the fraud set is a subsample we built):
#   1. m guessed wrong: half and double the true count, all three datasets.
#   2. fraud subsample: other random draws of the 5,000 normal rows (seeds 1, 2).
# Precision@m is always measured at the TRUE count, so rows are comparable.
# Output: results/group_isolated_checks.csv
# Run from research-skills/:  python src/scripts/check_group_isolated.py
import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import run_real
from run_real import load, REPO
from research_skills.group_detect import group_isolated_scores
from research_skills.evaluate import evaluate

rows = []


def run(check, name, X, y, m_used, fraud_seed=None):
    scores, iso, within = group_isolated_scores(X, m=m_used)
    r = evaluate(scores, y)
    rows.append({"check": check, "dataset": name, "fraud_seed": fraud_seed, "m_true": int(y.sum()),
                 "m_used": m_used, "precision_at_m": r["precision_at_m"], "auc": r["auc"],
                 "isolation": iso, "within": within})
    print(rows[-1], flush=True)


for name in ["optdigits", "musk", "fraud"]:
    X, y = load(name)
    m = int(y.sum())
    for factor in [0.5, 2.0]:
        run("m_guess", name, X, y, int(round(factor * m)), 0 if name == "fraud" else None)

for seed in [1, 2]:
    run_real.FRAUD_SEED = seed                     # load() reads this module setting
    X, y = load("fraud")
    run("fraud_subsample", "fraud", X, y, int(y.sum()), seed)

pd.DataFrame(rows).round(3).to_csv(REPO / "results" / "group_isolated_checks.csv", index=False)
