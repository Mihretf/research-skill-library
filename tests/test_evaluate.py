import numpy as np
import pytest
from research_skills.evaluate import evaluate
from research_skills.synth import make_data
from research_skills.svd_detect import svd_scores

def test_perfect_detector():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 9.0, 0.2, 8.0])   # anomalies score highest
    r = evaluate(scores, labels)
    assert r["precision_at_m"] == 1.0
    assert r["auc"] == 1.0

def test_backwards_detector():
    labels = np.array([0, 1, 0, 1])
    scores = np.array([9.0, 0.1, 8.0, 0.2])   # anomalies score lowest
    r = evaluate(scores, labels)
    assert r["precision_at_m"] == 0.0
    assert r["auc"] == 0.0

def test_hand_example():
    labels = np.array([0, 1, 0, 0])
    scores = np.array([0.1, 9.0, 0.3, 7.5])   # the example from chat
    r = evaluate(scores, labels)
    assert r["m"] == 1
    assert r["hits"] == 1

def test_strength_zero_is_coin_flip():
    # your saved sanity check: nothing planted, so nothing can be found
    X, labels = make_data(strength=0.0, seed=0)
    scores, _ = svd_scores(X)
    r = evaluate(scores, labels)
    assert r["auc"] == pytest.approx(0.5)
    # approx = "close enough", since decimals are rarely exact

def test_no_anomalies_raises():
    with pytest.raises(ValueError):
        evaluate(np.array([1.0, 2.0]), np.array([0, 0]))