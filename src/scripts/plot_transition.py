# scripts/plot_transition.py
import sys
import numpy as np
import matplotlib.pyplot as plt
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores

n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
# sys.argv = the words you typed after the command, as a list of text.
# "python -m scripts.plot_transition 4000" gives sys.argv[1] = "4000".
# int() turns the text "4000" into the number 4000.
# If you typed nothing extra, fall back to 1000 (the old run).

d = n // 2                  # keep the same shape ratio: d/n = 0.5
m = n // 50                 # anomalies = 2% of rows (20 for 1000, 80 for 4000)
# // = divide and drop the decimals, so you always get a whole number

strengths = np.arange(0, 12.5, 0.5)
caught = []
for s in strengths:
    hits = []
    for seed in range(5):
        X, labels = make_data(n=n, d=d, n_anomalies=m, strength=s, seed=seed)
        scores, k = svd_scores(X)
        hits.append(labels[scores.argsort()[-m:]].sum() / m if k > 0 else 0)
        # now a FRACTION caught (0 to 1), so 20 and 80 anomalies compare fairly
    caught.append(np.mean(hits))
    print(f"strength {s:4.1f} done ({len(caught)}/{len(strengths)}): caught {caught[-1]:.2f}", flush=True)
    # flush=True = show the line right away instead of waiting until the script ends

pred = np.sqrt(np.sqrt(d / n) * n / m)
plt.plot(strengths, caught, "o-", label=f"measured (n={n})")
plt.axvline(pred, color="r", ls="--", label=f"MP prediction = {pred:.2f}")
plt.xlabel("anomaly strength"); plt.ylabel("fraction of anomalies caught")
plt.legend(); plt.title(f"SVD detector: theory vs. measurement (n={n}, d={d})")
plt.savefig(f"figures/transition_n{n}.png", dpi=150)
# f"...{n}..." puts the number into the name: transition_n4000.png