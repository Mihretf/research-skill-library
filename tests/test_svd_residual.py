import numpy as np
from research_skills.synth import make_data
from research_skills.svd_detect import svd_residual_scores
from research_skills.norm_detect import norm_scores
from research_skills.evaluate import evaluate


def structured_data(n=500, d=100, n_anom=10, strength=8.0, seed=0):
    # Normal rows: noise plus two strong shared directions (the "normal
    # structure", like real features that move together). Anomalies: each row
    # pushed off that structure in its own random direction.
    rng = np.random.default_rng(seed)
    F, _ = np.linalg.qr(rng.standard_normal((d, 2)))        # 2 orthonormal factor directions
    X = rng.standard_normal((n, d)) + (5.0 * rng.standard_normal((n, 2))) @ F.T
    idx = rng.choice(n, n_anom, replace=False)
    for i in idx:
        v = rng.standard_normal(d)
        v -= F @ (F.T @ v)                                   # off the normal structure
        X[i] += strength * v / np.linalg.norm(v)
    labels = np.zeros(n, dtype=int)
    labels[idx] = 1
    return X, labels


def test_removes_normal_structure():
    X, labels = structured_data()
    scores, k = svd_residual_scores(X)
    assert k == 2                                            # the two shared directions
    res = evaluate(scores, labels)
    assert res["precision_at_m"] >= 0.8
    # the factor variance swamps the plain row norm, so removing it must help
    assert res["auc"] > evaluate(norm_scores(X), labels)["auc"]


def test_k0_equals_norm_baseline():
    X, _ = make_data(strength=0.0, seed=0)                   # pure noise: k = 0
    scores, k = svd_residual_scores(X)
    assert k == 0
    assert np.allclose(scores, norm_scores(X))
    assert (scores >= 0).all()
