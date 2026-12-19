import random

import pytest

from research_skills.lit.bench import (PUBLIC_FIELDS, claim, make_invented, make_wrong_author,
                                       make_wrong_year, public, shuffle_split,
                                       stratified_split)

REC = {"title": "Deep learning with coherent nanophotonic circuits", "year": 2017,
       "first_author": "Shen", "doi": "10.1038/nphoton.2017.93"}


def test_claim_keeps_only_claimed_fields():
    assert claim(REC) == {"title": REC["title"], "year": 2017, "first_author": "Shen"}


def test_wrong_year_shift_and_forbidden_years():
    for seed in range(30):
        c = make_wrong_year(REC, random.Random(seed), forbidden=[2016, 2018])
        assert c["year"] in {2014, 2015, 2019, 2020}
        assert c["title"] == REC["title"] and c["first_author"] == "Shen"


def test_wrong_year_respects_max_year():
    rec = {**REC, "year": 2025}
    for seed in range(20):
        assert make_wrong_year(rec, random.Random(seed))["year"] in {2022, 2023, 2024}


def test_wrong_year_raises_when_impossible():
    with pytest.raises(ValueError):
        make_wrong_year({**REC, "year": 2025}, random.Random(0), forbidden=[2022, 2023, 2024])


def test_wrong_author_never_picks_a_true_author():
    pool = ["Shen", "Harris", "shen", "Shastri", "Ríos", ""]
    for seed in range(30):
        c = make_wrong_author(REC, pool, random.Random(seed), true_families=["Harris"])
        assert c["first_author"] in {"Shastri", "Ríos"}
        assert c["year"] == 2017 and c["title"] == REC["title"]


def test_wrong_author_raises_without_options():
    with pytest.raises(ValueError):
        make_wrong_author(REC, ["Shen"], random.Random(0))


def test_make_invented_keeps_year_and_author():
    c = make_invented(REC, "A made-up title")
    assert c == {"title": "A made-up title", "year": 2017, "first_author": "Shen"}


def test_shuffle_split_is_deterministic_and_half_half():
    entries = [{"title": f"t{i}", "year": 2000, "first_author": "A", "label": i} for i in range(11)]
    b1, t1 = shuffle_split([dict(e) for e in entries], seed=0)
    b2, t2 = shuffle_split([dict(e) for e in entries], seed=0)
    assert [e["label"] for e in b1] == [e["label"] for e in b2]
    assert len(b1) == 6 and len(t1) == 5
    ids = [e["id"] for e in b1 + t1]
    assert ids == [f"ref{i:02d}" for i in range(1, 12)]   # ids follow shuffled order only
    assert sorted(e["label"] for e in b1 + t1) == list(range(11))
    b3, _ = shuffle_split([dict(e) for e in entries], seed=1)
    assert [e["label"] for e in b3] != [e["label"] for e in b1]


def test_stratified_split_halves_each_label():
    entries = ([{"label": "real", "n": i} for i in range(10)]
               + [{"label": "invented", "n": i} for i in range(5)]
               + [{"label": "wrong_year", "n": i} for i in range(5)]
               + [{"label": "wrong_author", "n": i} for i in range(5)])
    b, t = stratified_split([dict(e) for e in entries], seed=0)
    count = lambda half, lab: sum(e["label"] == lab for e in half)
    assert count(b, "real") == 5 and count(t, "real") == 5
    for lab in ("invented", "wrong_year", "wrong_author"):
        assert {count(b, lab), count(t, lab)} == {2, 3}
    assert abs(len(b) - len(t)) <= 1
    assert [e["id"] for e in b] == sorted(e["id"] for e in b)
    assert sorted(e["id"] for e in b + t) == [f"ref{i:02d}" for i in range(1, 26)]
    b2, _ = stratified_split([dict(e) for e in entries], seed=0)
    assert [e["id"] for e in b2] == [e["id"] for e in b]


def test_public_hides_everything_but_the_claim():
    e = {"id": "ref1", "title": "T", "year": 2000, "first_author": "A", "label": "invented", "true": {}}
    assert set(public(e)) == set(PUBLIC_FIELDS)
