import sys
import pandas as pd
import numpy as np
from research_skills.synth import make_data

name, mode, strength = sys.argv[1], sys.argv[2], float(sys.argv[3])
X, labels = make_data(strength=strength, mode=mode, seed=7)
df = pd.DataFrame(X)
if name.startswith("messy"):
    df.iloc[3, 5] = np.nan; df["const"] = 1; df["name"] = "x"
df.to_csv(f"data/{name}.csv", index=False)
pd.Series(labels).to_csv(f"../eval-labels/{name}_labels.csv", index=False)
# labels live OUTSIDE the repo, so an agent being evaluated can never read the answer key
print(name, "anomaly rows:", labels.nonzero()[0].tolist())