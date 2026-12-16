import sys
import pandas as pd
from research_skills.synth import make_data

mode = sys.argv[1] if len(sys.argv) > 1 else "shared"
X, labels = make_data(strength=8.0, mode=mode, seed=7)
pd.DataFrame(X).to_csv(f"data/demo_{mode}.csv", index=False)
pd.Series(labels).to_csv(f"data/demo_{mode}_labels.csv", index=False)
print("anomaly rows:", labels.nonzero()[0].tolist())