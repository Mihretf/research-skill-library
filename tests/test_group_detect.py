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
