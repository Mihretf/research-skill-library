# scripts/plot_spectrum.py
import numpy as np
import matplotlib.pyplot as plt
from research_skills.synth import make_data

n, d = 1000, 500
g = d / n                                   # the ratio, 0.5
a, b = (1 - np.sqrt(g))**2, (1 + np.sqrt(g))**2   # MP lower and upper edge
lam = np.linspace(a, b, 300)                # 300 x-points between the edges
mp = np.sqrt((b - lam) * (lam - a)) / (2 * np.pi * g * lam)   # MP curve shape

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, s in zip(axes, [0, 10]):
    X, _ = make_data(strength=s, seed=0)
    Xc = X - X.mean(axis=0)
    eig = np.linalg.svd(Xc, compute_uv=False)**2 / n
    ax.hist(eig, bins=60, density=True, alpha=0.6, label="eigenvalues")
    ax.plot(lam, mp, "r", label="Marchenko–Pastur (pure noise)")
    ax.axvline(b, color="r", ls="--", label=f"edge = {b:.2f}")
    ax.set_title(f"strength = {s}")
    ax.set_xlabel("spread along direction (eig)")
axes[0].legend()
plt.tight_layout()
plt.savefig("figures/spectrum.png", dpi=150)