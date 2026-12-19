import math
import random

import pytest

from research_skills.lit import fs

CAND = {"titles": ["Deep learning with coherent nanophotonic circuits"], "years": [2017],
        "first_authors": ["Shen"], "venue": "Nature Photonics"}
REF = {"title": "Deep learning with coherent nanophotonic circuits", "year": 2017, "first_author": "Shen"}


def test_levels():
    assert fs.title_level(0.97) == "high" and fs.title_level(0.9) == "mid" and fs.title_level(0.5) == "low"
    assert fs.author_level("Shen", ["Harris", "shen"]) == "exact"
    assert fs.author_level("Lima", ["Ferreira de Lima"]) == "fuzzy"
    assert fs.author_level("Shastry", ["Shastri"]) == "fuzzy"
    assert fs.author_level("Shen", ["Harris"]) == "no"
    assert fs.author_level("Shen", []) == fs.MISSING
    assert fs.year_level(2017, [2016, 2019]) == "near"
    assert fs.year_level(2017, [2017]) == "exact"
    assert fs.year_level(2017, [2014]) == "off"
    assert fs.year_level(2017, []) == fs.MISSING


def test_compare():
    assert fs.compare(REF, CAND) == {"title": "high", "author": "exact", "year": "exact", "venue": "yes"}
    v = fs.compare({**REF, "year": 2020, "first_author": "Harris"}, {**CAND, "venue": None})
    assert v == {"title": "high", "author": "no", "year": "off", "venue": "no"}


def synthetic(n=400, seed=0):
    """Matches agree on most clues, non-matches mostly disagree."""
    rng = random.Random(seed)
    X, y = [], []
    for i in range(n):
        match = i % 4 == 0
        good = 0.9 if match else 0.1
        pick = lambda levels: levels[0] if rng.random() < good else rng.choice(levels[1:])
        X.append({"title": pick(["high", "mid", "low"]), "author": pick(["exact", "fuzzy", "no"]),
                  "year": pick(["exact", "near", "off"]), "venue": rng.choice(["yes", "no"])})
        y.append(match)
    return X, y


def test_fit_supervised_signs_and_normalization():
    X, y = synthetic()
    p = fs.fit_supervised(X, y)
    for f in fs.FIELDS:
        assert math.isclose(sum(p["m"][f].values()), 1.0)
        assert math.isclose(sum(p["u"][f].values()), 1.0)
    w = fs.weights(p)
    assert w["title"]["high"] > 2 and w["title"]["low"] < 0
    assert w["author"]["exact"] > 1.5 and w["year"]["off"] < 0
    assert abs(w["venue"]["yes"]) < 0.5
    assert math.isclose(p["p"], 0.25)


def test_missing_levels_are_ignored():
    X, y = synthetic()
    w = fs.weights(fs.fit_supervised(X, y))
    v = {"title": "high", "author": "exact", "year": fs.MISSING, "venue": "yes"}
    assert fs.pair_score(v, w) == pytest.approx(w["title"]["high"] + w["author"]["exact"] + w["venue"]["yes"])


def test_em_recovers_the_supervised_direction():
    X, y = synthetic(n=800, seed=1)
    em = fs.fit_em(X)
    w = fs.weights(em)
    assert w["title"]["high"] > 1 and w["author"]["exact"] > 1 and w["year"]["exact"] > 1
    assert 0.15 < em["p"] < 0.35
    post = [fs.posterior(v, em) for v in X]
    acc = sum((g > 0.5) == t for g, t in zip(post, y)) / len(y)
    assert acc > 0.9


def test_best_candidate():
    w = {"title": {"high": 3, "mid": 1, "low": -2}, "author": {"exact": 2, "fuzzy": 1, "no": -1},
         "year": {"exact": 1, "near": 0, "off": -2}, "venue": {"yes": 0, "no": 0}}
    vs = [{"title": "low", "author": "no", "year": "off", "venue": "no"},
          {"title": "high", "author": "exact", "year": "near", "venue": "yes"}]
    assert fs.best_candidate(vs, w) == (5, 1)
    assert fs.best_candidate([], w) == (float("-inf"), None)


def test_tradeoff_and_choose_threshold():
    scores = [10, 9, 8, 7, 6, 5, 1, 0, -1, float("-inf")]
    is_fake = [False] * 6 + [False, True, True, True]
    pts = fs.tradeoff(scores, is_fake)
    assert pts[0]["fakes_caught"] == 1 and pts[0]["real_flagged"] == 0   # only -inf flagged
    assert pts[-1]["fakes_caught"] == 3 and pts[-1]["real_flagged"] == 7  # everything flagged
    best = fs.choose_threshold(scores, is_fake, max_real_rate=0.0)
    assert best["fakes_caught"] == 3 and best["real_flagged"] == 0
    assert 0 < best["threshold"] < 1 and best["threshold"] == 0.5
    loose = fs.choose_threshold(scores, is_fake, max_real_rate=0.2)
    assert loose["fakes_caught"] == 3 and loose["real_flagged"] == 0     # tie -> fewer real flagged
