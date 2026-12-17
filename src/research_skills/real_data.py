# research_skills/real_data.py
# Real anomaly-detection benchmarks from ADBench (Han et al., NeurIPS 2022).
# Files are downloaded once from the ADBench GitHub repo and cached in data/real/
# (gitignored). Each .npz holds X (features) and y (1 = anomaly, 0 = normal).
from pathlib import Path
import urllib.request
import numpy as np

BASE_URL = "https://raw.githubusercontent.com/Minqi824/ADBench/main/adbench/datasets/Classical/"
DATASETS = {
    "optdigits": "26_optdigits.npz",   # 5216 x 64, about 2.9% anomalies
    "musk": "25_musk.npz",             # 3062 x 166, about 3.2% anomalies
    "fraud": "13_fraud.npz",           # 284807 x 29, about 0.17% anomalies (46 MB download)
}
CACHE = Path(__file__).resolve().parents[2] / "data" / "real"


def load_adbench(name, cache_dir=CACHE):
    """Return X (float array, n x d) and y (int array, 1 = anomaly) for an ADBench dataset."""
    if name not in DATASETS:
        raise ValueError(f"unknown dataset {name!r}; choose from {sorted(DATASETS)}")
    cache_dir = Path(cache_dir)
    path = cache_dir / DATASETS[name]
    if not path.exists():
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(BASE_URL + DATASETS[name], tmp)
        tmp.replace(path)   # only a complete download gets the real name
    with np.load(path, allow_pickle=False) as f:
        X = np.asarray(f["X"], dtype=float)
        y = np.asarray(f["y"]).astype(int)
    return X, y
