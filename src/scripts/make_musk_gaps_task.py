# Build the musk_gaps agent tasks: raw ADBench musk with a random 1% of cells blanked
# (seed 0, the same gaps as random_gaps.py seed 0). Labels go outside the repo.
#   musk_gaps     rows in ADBench order (anomalies are rows 0-96, one contiguous block)
#   musk_gaps_v2  the same table with its rows shuffled (seed 0); the row map
#                 (new row i = original row rowmap[i]) is saved next to the labels
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from random_gaps import blank
from research_skills.real_data import load_adbench

X, y = load_adbench("musk")
Xg = blank(X, seed=0)
rowmap = np.random.default_rng(0).permutation(len(y))
Path("data").mkdir(exist_ok=True)
labels = Path("../eval-labels")
labels.mkdir(exist_ok=True)
cols = [f"f{i}" for i in range(Xg.shape[1])]
for task, order in [("musk_gaps", np.arange(len(y))), ("musk_gaps_v2", rowmap)]:
    pd.DataFrame(Xg[order], columns=cols).to_csv(f"data/{task}.csv", index=False)
    np.save(labels / f"{task}_labels.npy", y[order])
    a = np.flatnonzero(y[order])
    print(f"{task}: {Xg.shape}, {int(np.isnan(Xg).any(axis=1).sum())} rows with a gap, "
          f"{len(a)} anomalies at rows {a[:5].tolist()}...")
np.save(labels / "musk_gaps_v2_rowmap.npy", rowmap)
