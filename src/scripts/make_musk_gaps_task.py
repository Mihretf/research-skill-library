# Build the musk_gaps agent task: raw ADBench musk with a random 1% of cells blanked
# (seed 0, the same gaps as random_gaps.py seed 0). Labels go outside the repo.
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from random_gaps import blank
from research_skills.real_data import load_adbench

X, y = load_adbench("musk")
Xg = blank(X, seed=0)
Path("data").mkdir(exist_ok=True)
Path("../eval-labels").mkdir(exist_ok=True)
pd.DataFrame(Xg, columns=[f"f{i}" for i in range(Xg.shape[1])]).to_csv("data/musk_gaps.csv", index=False)
np.save("../eval-labels/musk_gaps_labels.npy", y)
print(f"musk_gaps: {Xg.shape}, {int(np.isnan(Xg).sum())} blank cells, "
      f"{int(np.isnan(Xg).any(axis=1).sum())} rows with a gap, {int(y.sum())} anomalies")
