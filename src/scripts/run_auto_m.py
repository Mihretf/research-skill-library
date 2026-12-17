# scripts/run_auto_m.py
# group_isolated with the group size chosen WITHOUT labels (pick_m): for each
# dataset, try every m in M_GRID and keep the m with the highest isolation score.
# Labels are used only afterwards, to score the result: precision at the TRUE
# anomaly count, and AUC. Same datasets and preprocessing as run_real.py.
# Output: results/group_isolated_auto_m.csv (one row per dataset; iso_m<k>
# columns hold the isolation score for every m tried).
# Run from research-skills/:  python src/scripts/run_auto_m.py
import sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_real import load, REPO
from research_skills.group_detect import pick_m, M_GRID
from research_skills.evaluate import evaluate

rows = []
for name in ["optdigits", "musk", "fraud"]:
    X, y = load(name)
    scores, m, isolation = pick_m(X, grid=M_GRID)
    r = evaluate(scores, y)                          # precision at the true count
    rows.append({"dataset": name, "m_true": int(y.sum()), "m_chosen": m,
                 "precision_at_true_m": r["precision_at_m"], "auc": r["auc"],
                 **{f"iso_m{k}": v for k, v in isolation.items()}})
    print(rows[-1], flush=True)

pd.DataFrame(rows).round(3).to_csv(REPO / "results" / "group_isolated_auto_m.csv", index=False)
