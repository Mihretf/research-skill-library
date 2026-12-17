import numpy as np


def mp_median(ratio):
    # The median eigenvalue of pure noise (variance 1) for data shaped d/n = ratio.
    # Pure-noise eigenvalues follow the Marchenko-Pastur (MP) curve, so we find
    # the point that splits the area under that curve in half.
    if ratio > 1:
        # more columns than rows: the nonzero eigenvalues are the ratio < 1
        # curve, stretched by `ratio`
        return ratio * mp_median(1 / ratio)
    a = (1 - np.sqrt(ratio))**2          # where the MP curve starts
    b = (1 + np.sqrt(ratio))**2          # where it ends (the "edge")
    x = np.linspace(a, b, 20001)
    density = np.sqrt(np.clip((b - x) * (x - a), 0, None)) / (2 * np.pi * ratio * x)
    area = np.cumsum(density)
    area /= area[-1]                     # running area, from 0 up to 1
    return float(np.interp(0.5, area, x))   # x where the area reaches one half


def _spectrum(X, noise_median=None, sigma2=None):
    # Shared by svd_scores and svd_residual_scores: centre X, take its SVD, and
    # count the k directions whose eigenvalue is above the Marchenko-Pastur edge.
    n, d = X.shape
    Xc = X - X.mean(axis=0)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    eig = S**2 / n
    if sigma2 is None:
        if noise_median is None:
            noise_median = mp_median(d / n)
        sigma2 = np.median(eig) / noise_median
    edge = sigma2 * (1 + np.sqrt(d / n))**2
    k = int(np.sum(eig > edge))
    return Xc, U, S, k


def svd_scores(X, noise_median=None, sigma2=None):
    # noise_median: leave it as None to use the correct MP median for X's shape.
    # Pass 0.8 to get the old behaviour back (only useful for comparisons).
    # sigma2: the noise variance, if you already know it. Real data never
    # tells you this; it's only for measuring what estimating it costs.
    n = X.shape[0]
    _, U, S, k = _spectrum(X, noise_median, sigma2)
    if k == 0:
        return np.zeros(n), 0
    proj = U[:, :k] * S[:k]
    scores = np.sum(proj**2, axis=1)
    return scores, k


def svd_residual_scores(X, noise_median=None, sigma2=None):
    # The opposite reading of the top-k directions: treat them as the data's
    # normal structure (on real data, strong shared directions are usually the
    # bulk of normal rows, not the anomalies) and score each row by its squared
    # distance from that k-dimensional subspace. When k = 0 nothing is removed,
    # so this equals the squared row norm after centring (the norm baseline).
    Xc, U, S, k = _spectrum(X, noise_median, sigma2)
    proj = U[:, :k] * S[:k]                      # each row's part inside the top-k subspace
    scores = np.sum(Xc**2, axis=1) - np.sum(proj**2, axis=1)
    return np.clip(scores, 0, None), k           # clip tiny negative rounding errors
