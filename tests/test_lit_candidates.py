from lit_fixtures import FakeClient, load

from research_skills.lit.candidates import (best_title_similarity, combine, from_crossref,
                                            from_openalex, get_candidates, merge)
from research_skills.lit.crossref import parse_item
from research_skills.lit.openalex import parse_work

TITLE = "Deep learning with coherent nanophotonic circuits"


def cr_rec():
    return parse_item(load("crossref_work.json")["message"])


def oa_rec():
    return parse_work(load("openalex_work.json"))


def test_from_sources_share_one_shape():
    a, b = from_crossref(cr_rec()), from_openalex(oa_rec())
    assert set(a) == set(b)
    assert a["key"] == b["key"] == "10.1038/nphoton.2017.93"
    assert b["openalex_id"] == "W2963000000" and b["referenced_works"] == ["W1", "W2"]
    assert a["first_authors"] == ["Shen"] and b["first_authors"] == ["Shen"]


def test_merge_keeps_every_year_and_spelling():
    a = from_crossref({**cr_rec(), "all_years": [2017], "first_author": "Ferreira de Lima"})
    b = from_openalex({**oa_rec(), "year": 2018})
    m = merge(a, b)
    assert m["years"] == [2017, 2018]
    assert m["first_authors"] == ["Ferreira de Lima", "Shen"]
    assert m["sources"] == ["crossref", "openalex"]
    assert m["openalex_id"] == "W2963000000"   # filled from the OpenAlex side


def test_combine_dedupes_by_doi_and_ranks_by_title():
    other = {**cr_rec(), "doi": "10.1/other", "title": "Unrelated thermal crosstalk study"}
    cands = combine(TITLE, [other, cr_rec()], [oa_rec()], k=5)
    assert len(cands) == 2
    assert cands[0]["doi"] == "10.1038/nphoton.2017.93"
    assert cands[0]["sources"] == ["crossref", "openalex"]
    assert len(combine(TITLE, [other, cr_rec()], [oa_rec()], k=1)) == 1


def test_best_title_similarity_uses_any_title():
    c = {"titles": ["Something else", TITLE]}
    assert best_title_similarity(TITLE, c) == 1.0
    assert best_title_similarity(TITLE, {"titles": []}) == 0.0


def test_get_candidates_queries_both_sources():
    def respond(url, p):
        if "crossref" in url:
            return load("crossref_search.json")
        return {"results": [load("openalex_work.json")], "meta": {"count": 1}}
    c = FakeClient(respond)
    cands = get_candidates(c, {"title": TITLE, "year": 2017, "first_author": "Shen"})
    assert cands[0]["doi"] == "10.1038/nphoton.2017.93"
    assert "openalex" in cands[0]["sources"] and "crossref" in cands[0]["sources"]
    assert c.calls[0][1]["query.author"] == "Shen"
    assert len(cands) <= 5
