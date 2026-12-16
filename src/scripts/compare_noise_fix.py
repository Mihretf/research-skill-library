# scripts/compare_noise_fix.py
# Runs the same sweep as plot_transition.py twice: once with the old noise
# estimate (median / 0.8) and once with the fixed one (median / MP median),
# and puts both curves on one chart next to the MP prediction.
import sys
import numpy as np
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores, mp_median

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
d = n // 2
m = n // 50
strengths = np.arange(0, 12.5, 0.5)

runs = {"old: median / 0.8": 0.8,
        f"fixed: median / {mp_median(d / n):.3f}": None}
results = {}
for name, noise_median in runs.items():
    caught = []
    for s in strengths:
        hits = []
        for seed in range(5):
            X, labels = make_data(n=n, d=d, n_anomalies=m, strength=s, seed=seed)
            scores, k = svd_scores(X, noise_median=noise_median)
            hits.append(labels[scores.argsort()[-m:]].sum() / m if k > 0 else 0)
        caught.append(np.mean(hits))
        print(f"{name}  strength {s:4.1f}: caught {caught[-1]:.2f}", flush=True)
    results[name] = caught

pred = np.sqrt(np.sqrt(d / n) * n / m)
plt.figure(figsize=(8, 5))
for (name, caught), style in zip(results.items(), ["s--", "o-"]):
    plt.plot(strengths, caught, style, label=name)
plt.axvline(pred, color="r", ls=":", label=f"MP prediction = {pred:.2f}")
plt.xlabel("anomaly strength"); plt.ylabel("fraction of anomalies caught")
plt.title(f"Noise-estimate fix: old vs. fixed detector (n={n}, d={d})")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig(f"figures/noise_fix_n{n}.png", dpi=150)
print(f"saved figures/noise_fix_n{n}.png")
