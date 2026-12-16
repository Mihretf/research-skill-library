# scripts/sweep_group.py
# Can a group-similarity detector (truncated power method) find shared-direction
# anomalies BELOW the Marchenko-Pastur / BBP threshold where SVD goes blind?
# Shared mode only, and only the interesting zone around the threshold (5.95).
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores
from research_skills.norm_detect import norm_scores
from research_skills.group_detect import group_scores
from research_skills.evaluate import evaluate

n, d, m = 1000, 500, 20
detectors = {"svd": lambda X: svd_scores(X)[0], "norm": norm_scores,
             "group": lambda X: group_scores(X, m=m)[0]}
# note: group_scores is TOLD the group size m (= the true number of anomalies);
# svd and norm are not. That's an advantage, and it's reported as one.

rows = []
for s in np.arange(3, 9.5, 0.5):
    for seed in range(5):
        X, labels = make_data(n=n, d=d, n_anomalies=m, strength=s, mode="shared", seed=seed)
        for name, fn in detectors.items():
            r = evaluate(fn(X), labels)
            rows.append({"detector": name, "strength": s, "seed": seed, **r})
    print(f"strength {s:3.1f} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/sweep_group.csv", index=False)

pred = np.sqrt(np.sqrt(d / n) * n / m)
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
for ax, metric in zip(axes, ["precision_at_m", "auc"]):
    for name, style in [("svd", "o-"), ("norm", "s--"), ("group", "^-")]:
        curve = df[df["detector"] == name].groupby("strength")[metric].mean()
        ax.plot(curve.index, curve.values, style, ms=4, label=name)
    ax.axvline(pred, color="r", ls=":", label=f"MP prediction = {pred:.2f}")
    ax.set_xlabel("anomaly strength"); ax.set_ylabel(metric); ax.grid(alpha=0.3)
axes[0].legend()
fig.suptitle("Shared-direction anomalies: SVD vs row norm vs group similarity (n=1000, d=500, m=20, 5 seeds)")
plt.tight_layout()
plt.savefig("figures/sweep_group.png", dpi=150)
