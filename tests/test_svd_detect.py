import numpy as np
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores

def test_pure_noise_finds_nothing():
    X, _ = make_data(strength=0.0, seed=0)
    # strength 0 = no anomalies really planted, so this is pure noise
    scores, k = svd_scores(X)
    assert k == 0
    # The MP edge should stop SVD from "finding" luck patterns

def test_strong_anomalies_found():
    X, labels = make_data(strength=10.0, seed=0)
    scores, k = svd_scores(X)
    assert k == 1
    # one shared tilt, so exactly one real direction
    top20 = scores.argsort()[-20:]
    assert labels[top20].sum() >= 18
    # at least 18 of the 20 most suspicious rows must be real anomalies

def test_scores_shape_and_sign():
    X, _ = make_data(n=200, d=50, seed=0)
    scores, _ = svd_scores(X)
    assert scores.shape == (200,)
    # one score per row
    assert (scores >= 0).all()
    # squared numbers can never be negative
    # .all() = "True only if EVERY item is True"