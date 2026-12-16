import numpy as np
import matplotlib.pyplot as plt
from research_skills.synth import make_data

strengths = [0, 1, 3, 6]
fig, axes = plt.subplots(1, 4, figsize=(16, 3.5))
# 1 row of 4 small plots, one per strength

for ax, s in zip(axes, strengths):
    X, labels = make_data(strength=s, seed=0)
    rng = np.random.default_rng(0)
    rng.standard_normal((1000, 500))          # skip the same draws make_data used for X...
    u = rng.standard_normal(500); u /= np.linalg.norm(u)   # ...to rebuild the exact same u
    score = X @ u
    # @ = multiply each row by u and add it up: "how far does this row lean along the tilt?"
    ax.hist(score[labels == 0], bins=40, alpha=0.6, label="normal")
    ax.hist(score[labels == 1], bins=10, alpha=0.8, label="anomaly")
    ax.set_title(f"strength = {s}")
ax.legend()
plt.tight_layout()
plt.savefig("figures/synth_strength.png", dpi=150)