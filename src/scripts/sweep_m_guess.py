# scripts/sweep_m_guess.py
# The group detector is told the group size m. How much does it lose when the
# guess is wrong? True m = 20; guesses from 4x too small to 4x too big, at the
# strengths around the MP prediction (5.95). SVD is included for comparison.
import pandas as pd
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores
from research_skills.group_detect import group_scores
from research_skills.evaluate import evaluate

guesses = [5, 10, 20, 40, 80]
rows = []
for s in [5.5, 6.0, 6.5]:
    for seed in range(5):
        X, labels = make_data(strength=s, seed=seed)   # n=1000, d=500, m=20, shared
        for g in guesses:
            r = evaluate(group_scores(X, m=g)[0], labels)
            rows.append({"detector": f"group_m{g}", "m_guess": g, "strength": s, "seed": seed, **r})
        r = evaluate(svd_scores(X)[0], labels)
        rows.append({"detector": "svd", "m_guess": None, "strength": s, "seed": seed, **r})
    print(f"strength {s} done", flush=True)

df = pd.DataFrame(rows)
df.to_csv("results/sweep_m_guess.csv", index=False)
print(df.pivot_table(index="detector", columns="strength", values="precision_at_m").round(2).to_string())
