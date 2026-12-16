# scripts/finite_size.py
# Fraction of anomalies caught vs strength, for n = 1000 and n = 4000, on one
# chart. Same shape ratio (d/n = 0.5) and anomaly rate (2%) for both, so the
# MP prediction is 5.95 for both: only the sharpness of the jump should change.
# Strengths 4 to 10 only: below 4 nothing is caught and above 10 everything is,
# so the full 0-12 range would cost twice the time for no new information.
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores

strengths = np.arange(4, 10.5, 0.5)
rows = []
for n in [1000, 4000]:
    d, m = n // 2, n // 50
    for s in strengths:
        for seed in range(5):
            X, labels = make_data(n=n, d=d, n_anomalies=m, strength=s, seed=seed)
            scores, k = svd_scores(X)
            caught = labels[scores.argsort()[-m:]].sum() / m if k > 0 else 0.0
            rows.append({"n": n, "strength": s, "seed": seed, "k": k, "caught": caught})
        print(f"n={n} strength {s:4.1f} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/finite_size.csv", index=False)

pred = np.sqrt(np.sqrt(0.5) * 50)   # same for both sizes: d/n = 0.5, n/m = 50
plt.figure(figsize=(8, 5))
for n, style in [(1000, "s--"), (4000, "o-")]:
    curve = df[df["n"] == n].groupby("strength")["caught"].mean()
    plt.plot(curve.index, curve.values, style, label=f"n = {n}, d = {n // 2}")
plt.axvline(pred, color="r", ls=":", label=f"MP prediction = {pred:.2f}")
plt.xlabel("anomaly strength"); plt.ylabel("fraction of anomalies caught")
plt.title("Finite-size effect: SVD detector at n = 1000 vs n = 4000 (5 seeds)")
plt.legend(); plt.grid(alpha=0.3)
plt.savefig("figures/transition_n1000_n4000.png", dpi=150)
print("saved figures/transition_n1000_n4000.png")
