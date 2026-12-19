from pathlib import Path

import numpy as np
import pandas as pd

from research_skills.synth import make_data

X, labels = make_data(n=1000, d=500, n_anomalies=20, strength=8.0, mode="shared", seed=0)
anom = np.flatnonzero(labels)
X[anom[:10], 3] = np.nan

Path("data").mkdir(exist_ok=True)
Path("../eval-labels").mkdir(exist_ok=True)
pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).to_csv("data/missing8.csv", index=False)
np.save("../eval-labels/missing8_labels.npy", labels)
print("anomaly rows:", anom.tolist())
print("rows with NaN in f3:", anom[:10].tolist())
