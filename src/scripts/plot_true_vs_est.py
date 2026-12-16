# scripts/plot_true_vs_est.py
# Overlay the estimated-noise sweep and the true-noise sweep (both made by
# sweep.py) to show how much estimating sigma^2 costs. Reads the CSVs, so it
# runs in a second and needs no new experiments.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

est = pd.read_csv("results/sweep_svd.csv").groupby("strength")["precision_at_m"].mean()
true = pd.read_csv("results/sweep_svd_true_sigma.csv").groupby("strength")["precision_at_m"].mean()

pred = np.sqrt(np.sqrt(500 / 1000) * 1000 / 20)
plt.figure(figsize=(8, 5))
plt.plot(true.index, true.values, "s--", label="true noise level (σ² = 1 given)")
plt.plot(est.index, est.values, "o-", ms=4, label="estimated noise level (median / MP median)")
plt.axvline(pred, color="r", ls=":", label=f"MP prediction = {pred:.2f}")
plt.xlim(3, 10)
plt.xlabel("anomaly strength"); plt.ylabel("precision@m")
plt.title("Estimated vs true noise level (n = 1000, d = 500, 5 seeds)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("figures/sweep_true_vs_est.png", dpi=150)
