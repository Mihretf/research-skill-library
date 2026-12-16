import numpy as np


def norm_scores(X):
    Xc = X - X.mean(axis=0)
    return np.sum(Xc**2, axis=1)
    # each row's squared length: "how far is this row from the centre?"
    # normal rows are about 500, and an anomaly adds strength² on top
