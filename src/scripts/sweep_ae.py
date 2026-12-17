import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores
from research_skills.norm_detect import norm_scores
from research_skills.group_detect import group_scores
from research_skills.ae_detect import ae_scores
from research_skills.evaluate import evaluate

detectors = {
    "svd": lambda X: svd_scores(X)[0],
    "norm": norm_scores,
    "group": lambda X: group_scores(X)[0],
    "ae": ae_scores,
}

rows = []
for mode in ["shared", "independent"]:
    for s in np.arange(0, 16, 1):
        for seed in range(3):
            X, labels = make_data(strength=s, mode=mode, seed=seed)
            for name, fn in detectors.items():
                r = evaluate(fn(X), labels)
                rows.append({"mode": mode, "detector": name, "strength": s, "seed": seed, **r})
        print(mode, s, "done")

df = pd.DataFrame(rows)
df.to_csv("results/sweep_ae.csv", index=False)

fig, axes = plt.subplots(1, 2, figsize=(13, 4), sharey=True)
for ax, mode in zip(axes, ["shared", "independent"]):
    sub = df[df["mode"] == mode]
    for name in detectors:
        c = sub[sub["detector"] == name].groupby("strength")["auc"].mean()
        ax.plot(c.index, c.values, "o-", ms=3, label=name)
    ax.axhline(0.5, color="gray", ls=":")
    ax.set_title(f"mode = {mode}"); ax.set_xlabel("anomaly strength")
axes[0].set_ylabel("AUC"); axes[0].legend()
plt.tight_layout()
plt.savefig("figures/sweep_ae.png", dpi=150)