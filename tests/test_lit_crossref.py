from lit_fixtures import FakeClient, load

from research_skills.lit.crossref import API, parse_item, search, work_by_doi


def test_parse_item_uses_first_sequence_author_and_all_years():
    r = parse_item(load("crossref_work.json")["message"])
    assert r["first_author"] == "Shen"            # sequence=first, not list order
    assert r["year"] == 2017 and r["all_years"] == [2017]
    assert r["venue"] == "Nature Photonics"
    assert r["doi"] == "10.1038/nphoton.2017.93"
    assert r["author_families"] == ["Harris", "Shen"]


def test_parse_item_missing_fields():
    r = parse_item({"title": ["T"], "author": [{"name": "Some Consortium"}]})
    assert r["first_author"] is None and r["year"] is None and r["all_years"] == []


def test_work_by_doi_hits_doi_url_and_handles_404():
    c = FakeClient(lambda url, p: load("crossref_work.json"))
    assert work_by_doi(c, "10.1038/nphoton.2017.93")["first_author"] == "Shen"
    assert c.calls[0][0] == f"{API}/10.1038/nphoton.2017.93"
    assert work_by_doi(FakeClient(lambda url, p: None), "10.1/x") is None


def test_search_adds_author_only_when_given():
    c = FakeClient(lambda url, p: load("crossref_search.json"))
    assert len(search(c, "Deep learning", rows=5)) == 3
    search(c, "Deep learning", author="Shen", rows=5)
    assert c.calls[0][1] == {"query.bibliographic": "Deep learning", "rows": 5}
    assert c.calls[1][1] == {"query.bibliographic": "Deep learning", "rows": 5, "query.author": "Shen"}
