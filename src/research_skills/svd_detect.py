import numpy as np

def svd_scores(X):
    n, d = X.shape
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = S**2 / n
    sigma2 = np.median(eig) / 0.8
    edge = sigma2 * (1 + np.sqrt(d / n))**2
    k = int(np.sum(eig > edge))
    if k == 0:
        return np.zeros(n), 0
    proj = U[:, :k] * S[:k]
    scores = np.sum(proj**2, axis=1)
    return scores, k