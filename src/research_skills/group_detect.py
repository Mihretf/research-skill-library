import numpy as np


def group_scores(X, m=20, iters=10):
    # Find the tightest group of m rows that point in similar directions, then
    # score every row by how similar it is to that group.
    # Step 3 below is the truncated power method (Yuan & Zhang, 2013): SVD's
    # power iteration, forced to stay inside a group of m rows.
    Xc = X - X.mean(axis=0)
    Xn = Xc / np.linalg.norm(Xc, axis=1, keepdims=True)   # every row length 1
    G = Xn @ Xn.T                                          # cosine similarity, n x n
    np.fill_diagonal(G, 0.0)                               # ignore "similar to itself"
    n = G.shape[0]
    rows = np.arange(n)[:, None]

    # one starting group per row: the row + its m-1 most similar rows
    V = np.zeros((n, n))
    V[rows, np.argpartition(-G, m - 1, axis=1)[:, : m - 1]] = 1.0
    V[np.arange(n), np.arange(n)] = 1.0

    for _ in range(iters):
        S = V @ G                                          # each row's similarity to each group
        top = np.argpartition(-S, m - 1, axis=1)[:, :m]    # the m rows closest to each group
        V = np.zeros((n, n))
        V[rows, top] = 1.0

    quality = ((V @ G) * V).sum(axis=1) / (m * (m - 1))    # mean similarity inside each group
    best = int(np.argmax(quality))
    scores = G @ V[best]                                   # similarity of every row to best group
    return scores, float(quality[best])
