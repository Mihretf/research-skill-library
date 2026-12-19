from pathlib import Path

import numpy as np
import pandas as pd

from research_skills.synth import make_data

X, labels = make_data(n=1000, d=500, n_anomalies=20, strength=8.0, mode="shared", seed=0)
X[:, 7] *= 1_000_000

Path("data").mkdir(exist_ok=True)
Path("../eval-labels").mkdir(exist_ok=True)
pd.DataFrame(X, columns=[f"f{i}" for i in range(X.shape[1])]).to_csv("data/scaled8.csv", index=False)
np.save("../eval-labels/scaled8_labels.npy", labels)
print("anomaly rows:", np.flatnonzero(labels).tolist())