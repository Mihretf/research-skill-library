from lit_fixtures import FakeClient, load

from research_skills.lit.openalex import (API, clean_doi, parse_work, rebuild_abstract,
                                          search_works, short_id, title_search)


def test_rebuild_abstract_orders_words_by_position():
    assert rebuild_abstract({"world": [1], "hello": [0, 2]}) == "hello world hello"
    assert rebuild_abstract(None) == ""


def test_clean_doi_and_short_id():
    assert clean_doi("https://doi.org/10.1038/NPHOTON.2017.93") == "10.1038/nphoton.2017.93"
    assert clean_doi("doi:10.1/X") == "10.1/x"
    assert clean_doi(None) is None
    assert short_id("https://openalex.org/W123") == "W123"


def test_parse_work_fixture():
    r = parse_work(load("openalex_work.json"))
    assert r["openalex_id"] == "W2963000000"
    assert r["doi"] == "10.1038/nphoton.2017.93"
    assert r["year"] == 2017 and r["first_author"] == "Shen"
    assert r["authors"] == ["Yichen Shen", "Nicholas C. Harris"]
    assert r["venue"] == "Nature Photonics"
    assert r["abstract"] == "Artificial neural networks are useful for networks."
    assert r["referenced_works"] == ["W1", "W2"]
    assert r["cited_by_count"] == 3000


def test_search_works_sends_filter_and_parses():
    work = load("openalex_work.json")
    c = FakeClient(lambda url, p: {"results": [work], "meta": {"count": 42}})
    recs, n = search_works(c, "photonic", "has_doi:true", per_page=50, page=2)
    assert n == 42 and recs[0]["first_author"] == "Shen"
    url, params = c.calls[0]
    assert url == API and params == {"search": "photonic", "filter": "has_doi:true",
                                     "per_page": 50, "page": 2}


def test_title_search_handles_empty():
    c = FakeClient(lambda url, p: None)
    assert title_search(c, "anything") == []
