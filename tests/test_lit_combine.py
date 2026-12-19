import numpy as np

from research_skills.lit import combine


def test_feature_matrix_replaces_missing_scores():
    X = combine.feature_matrix([3.0, float("-inf"), None], [2, 0, 1], floor=-20.0)
    assert X.tolist() == [[3.0, 2.0], [-20.0, 0.0], [-20.0, 1.0]]


def test_floor_from_ignores_missing():
    assert combine.floor_from([1.0, -4.0, float("-inf"), None]) == -9.0


def test_fit_learns_low_score_means_fake():
    rng = np.random.default_rng(0)
    real = np.column_stack([rng.normal(6, 1, 80), rng.poisson(3, 80)])
    fake = np.column_stack([rng.normal(-3, 1, 20), rng.poisson(1, 20)])
    X = np.vstack([real, fake])
    y = [0] * 80 + [1] * 20
    m = combine.fit(X, y)
    coefs = combine.standardized_coefs(m)
    assert coefs["fs_score"] < 0                      # higher evidence -> less likely fake
    p = combine.p_fake(m, X)
    assert p[80:].min() > p[:80].max()
