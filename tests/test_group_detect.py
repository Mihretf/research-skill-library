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
