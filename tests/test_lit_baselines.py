from lit_fixtures import FakeClient, load

from research_skills.lit.baselines import check_v2, check_v3, is_flagged

TITLE = "Deep learning with coherent nanophotonic circuits"


def client():
    return FakeClient(lambda url, p: load("crossref_search.json"))


def test_v2_picks_best_title_of_top_hits_and_passes_correct_claim():
    r = check_v2(client(), {"title": TITLE, "year": 2017, "first_author": "Shen"})
    assert r["status"] == "ok" and not is_flagged(r)
    assert r["doi"] == "10.1038/nphoton.2017.93" and r["title_similarity"] == 1.0


def test_v2_flags_wrong_year_and_wrong_author():
    r = check_v2(client(), {"title": TITLE, "year": 2015, "first_author": "Shen"})
    assert r["problems"] == ["year_mismatch"] and is_flagged(r)
    r = check_v2(client(), {"title": TITLE, "year": 2017, "first_author": "Shastri"})
    assert r["problems"] == ["author_mismatch"]


def test_v2_flags_invented_title():
    r = check_v2(client(), {"title": "Graphene plasmonic synapses for mid-infrared computing",
                            "year": 2017, "first_author": "Shen"})
    assert "title_mismatch" in r["problems"]


def test_v2_not_found():
    c = FakeClient(lambda url, p: {"message": {"items": []}})
    r = check_v2(c, {"title": TITLE, "year": 2017, "first_author": "Shen"})
    assert r["status"] == "not_found" and is_flagged(r)


def test_v3_puts_author_in_query_v2_does_not():
    c = client()
    check_v2(c, {"title": TITLE, "year": 2017, "first_author": "Shen"})
    check_v3(c, {"title": TITLE, "year": 2017, "first_author": "Shen"})
    assert "query.author" not in c.calls[0][1]
    assert c.calls[1][1]["query.author"] == "Shen"
