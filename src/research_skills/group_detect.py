import numpy as np


def _candidate_groups(X, m, iters):
    # The search shared by group_scores and group_isolated_scores. Returns the
    # cosine matrix G (diagonal zeroed), the n candidate groups V (one 0/1 row
    # per starting row) and S = V @ G (S[c, j] = summed similarity of row j to
    # the members of group c).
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

    return G, V, V @ G


def group_scores(X, m=20, iters=10):
    # Find the tightest group of m rows that point in similar directions, then
    # score every row by how similar it is to that group.
    G, V, S = _candidate_groups(X, m, iters)
    quality = (S * V).sum(axis=1) / (m * (m - 1))          # mean similarity inside each group
    best = int(np.argmax(quality))
    scores = G @ V[best]                                   # similarity of every row to best group
    return scores, float(quality[best])


def group_isolated_scores(X, m=20, iters=10):
    # Same search, different winner. On real data the tightest group is often a
    # cluster of normal rows, but such a cluster sits inside a crowd of similar
    # rows; a real anomaly group should be tight AND far from everyone else. So
    # each candidate group is scored as
    #     isolation = mean similarity inside the group
    #               - mean similarity of its m nearest rows outside the group to it
    # and the group with the highest isolation wins.
    # Returns (scores, isolation, within) for the winning group.
    G, V, S = _candidate_groups(X, m, iters)
    within = (S * V).sum(axis=1) / (m * (m - 1))
    outside = np.where(V > 0, -np.inf, S / m)              # each outside row's mean similarity to the group
    nearest = np.partition(outside, -m, axis=1)[:, -m:]    # the m closest outside rows
    isolation = within - nearest.mean(axis=1)
    best = int(np.argmax(isolation))
    scores = G @ V[best]
    return scores, float(isolation[best]), float(within[best])


def group_residual_scores(X, m=20, iters=10):
    # Group search after removing the normal structure. On real data the
    # tightest group of m rows is usually a cluster of normal rows, and those
    # clusters live in the strong directions above the Marchenko-Pastur edge.
    # Project those top-k directions out (svd_residual_matrix), then run
    # group_scores on what is left. Limit: an anomaly group strong enough to
    # cross the edge itself is projected out too, so this only helps for groups
    # below the edge (plain svd already finds the ones above it).
    from research_skills.svd_detect import svd_residual_matrix
    R, k = svd_residual_matrix(X)
    scores, quality = group_scores(R, m=m, iters=iters)
    return scores, quality, k


M_GRID = (10, 15, 20, 30, 50, 75, 100, 150, 200)


def pick_m(X, grid=M_GRID, iters=10):
    # Choose the group size without labels: run group_isolated_scores for every
    # m in the grid and keep the m whose winning group has the highest isolation.
    # Idea: too small an m leaves the rest of the anomalies as the "nearest
    # outside rows" (low isolation); too large pulls normal rows into the group
    # (low within-group similarity). Sizes >= the number of rows are skipped.
    # Returns (scores for the chosen m, chosen m, {m: isolation} for every m tried).
    results = {m: group_isolated_scores(X, m=m, iters=iters)
               for m in grid if m < X.shape[0]}
    isolation = {m: r[1] for m, r in results.items()}
    best = max(isolation, key=isolation.get)
    return results[best][0], best, isolation
