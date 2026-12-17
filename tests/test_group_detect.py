import numpy as np
from research_skills.synth import make_data
from research_skills.group_detect import group_scores


def test_scores_shape_and_quality_range():
    X, _ = make_data(n=200, d=50, n_anomalies=10, seed=0)
    scores, quality = group_scores(X, m=10)
    assert scores.shape == (200,)
    # one score per row
    assert -1.0 <= quality <= 1.0
    # quality is a mean cosine similarity, so it must lie between -1 and 1


def test_finds_group_below_svd_threshold():
    # strength 6.0 is right at the MP prediction (5.95), where SVD catches ~19%
    X, labels = make_data(strength=6.0, seed=0)
    scores, _ = group_scores(X, m=20)
    top20 = scores.argsort()[-20:]
    assert labels[top20].sum() >= 18


def test_group_residual_beats_group_with_normal_structure():
    # Normal structure: 2 strong shared directions in every row. Planted: a
    # group of 20 rows at strength 5.5, below the SVD edge. Plain group locks
    # onto rows that lie far out along the strong directions; removing them first
    # leaves the planted group as the tightest thing remaining.
    from research_skills.group_detect import group_residual_scores
    from research_skills.evaluate import evaluate
    X, labels = make_data(n=1000, d=500, n_anomalies=20, strength=5.5, seed=0)
    rng = np.random.default_rng(100)
    F, _ = np.linalg.qr(rng.standard_normal((500, 2)))
    X = X + (5.0 * rng.standard_normal((1000, 2))) @ F.T

    plain = evaluate(group_scores(X, m=20)[0], labels)["precision_at_m"]
    scores, _, k = group_residual_scores(X, m=20)
    resid = evaluate(scores, labels)["precision_at_m"]
    assert k == 2                      # only the normal structure is above the edge
    assert plain <= 0.2
    assert resid >= 0.8


def crowded_clusters(seed=1, n=1000, d=100, m=20):
    # The anomalies are a tight group, but big clusters of normal rows are a
    # little tighter (mirrors results/group_real_diagnosis.csv).
    rng = np.random.default_rng(seed)
    C = rng.standard_normal((4, d))
    C /= np.linalg.norm(C, axis=1, keepdims=True)              # 3 normal centres + 1 anomaly centre
    X = rng.standard_normal((n, d))
    labels = np.zeros(n, dtype=int)
    idx = rng.choice(n, m, replace=False)
    labels[idx] = 1
    normal = np.flatnonzero(labels == 0)
    X[normal] += 1.5 * np.sqrt(d) * C[rng.integers(0, 3, len(normal))]
    X[idx] += 1.2 * np.sqrt(d) * C[3]
    return X, labels


def test_group_isolated_beats_group_when_normal_clusters_are_tighter():
    # Plain group picks a normal cluster; the isolation score should pick the
    # anomalies, because a normal cluster sits in a crowd of similar rows.
    from research_skills.group_detect import group_isolated_scores
    from research_skills.evaluate import evaluate
    X, labels = crowded_clusters()
    m = 20
    plain, plain_q = group_scores(X, m=m)
    iso, _, within = group_isolated_scores(X, m=m)
    assert evaluate(plain, labels)["precision_at_m"] <= 0.1
    assert evaluate(iso, labels)["precision_at_m"] >= 0.9
    assert within < plain_q            # the anomalies really are the looser group


def test_pick_m_finds_group_size_without_labels():
    from research_skills.group_detect import pick_m
    from research_skills.evaluate import evaluate
    X, labels = crowded_clusters()     # 20 planted anomalies
    scores, m, isolation = pick_m(X, grid=(10, 15, 20, 30, 50))
    assert m == 20
    assert set(isolation) == {10, 15, 20, 30, 50}
    assert evaluate(scores, labels)["precision_at_m"] >= 0.9
