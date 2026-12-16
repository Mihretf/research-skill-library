import numpy as np
import pandas as pd
# pandas = Python's spreadsheet library. A "DataFrame" is a table with named columns.
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores
from research_skills.evaluate import evaluate

import sys

n, d, m = 1000, 500, 20
true_sigma = "--true-sigma" in sys.argv
# "python src/scripts/sweep.py --true-sigma" = cheat run: give the detector the
# real noise variance (1.0) instead of letting it estimate it from the data.
tag = "_true_sigma" if true_sigma else ""
rows = []
# an empty list. We'll add one entry per (strength, seed) run.

for s in np.arange(0, 12.5, 0.5):
    for seed in range(5):
        X, labels = make_data(n=n, d=d, n_anomalies=m, strength=s, seed=seed)
        scores, k = svd_scores(X, sigma2=1.0 if true_sigma else None)
        r = evaluate(scores, labels)
        rows.append({"strength": s, "seed": seed, "k": k,
                     "precision_at_m": r["precision_at_m"], "auc": r["auc"]})
        # .append = add to the end of the list. Each entry is one line of the table.

df = pd.DataFrame(rows)
# Turn the list into a table: 25 strengths x 5 seeds = 125 rows, 5 columns.

df.to_csv(f"results/sweep_svd{tag}.csv", index=False)
# Save the RAW table. index=False = don't add an extra row-number column.
# Why save raw: anyone (or you, later) can redo any plot without rerunning.

summary = df.groupby("strength")[["precision_at_m", "auc"]].mean()
# groupby("strength") = gather the 5 seeds for each strength together.
# .mean() = average them, giving one row per strength.
print(summary.round(2))

pred = np.sqrt(np.sqrt(d / n) * n / m)
plt.plot(summary.index, summary["precision_at_m"], "o-", label="precision@m")
plt.plot(summary.index, summary["auc"], "s-", label="AUC")
# summary.index = the strengths (groupby made them the row labels).
# "o-" = circles joined by a line, "s-" = squares.
plt.axvline(pred, color="r", ls="--", label=f"MP prediction = {pred:.2f}")
plt.axhline(0.5, color="gray", ls=":", label="coin flip (AUC 0.5)")
# axhline = a horizontal line, so you can see where AUC equals pure guessing.
plt.xlabel("anomaly strength"); plt.ylabel("score")
plt.title("SVD detector: precision@m and AUC vs strength (5 seeds)")
plt.legend()
plt.savefig(f"figures/sweep_svd{tag}.png", dpi=150)