from datetime import date

from lit_fixtures import FakeClient, load

from research_skills.lit import neighbours as nb
from research_skills.lit.openalex import API, count_citing_among, work_by_doi


def rec(wid, refs=(), cited=0, pub="2020-01-01"):
    return {"openalex_id": wid, "referenced_works": list(refs), "cited_by_count": cited,
            "publication_date": pub}


def test_work_by_doi_and_parse_publication_date():
    w = {**load("openalex_work.json"), "publication_date": "2017-06-12"}
    c = FakeClient(lambda url, p: w)
    r = work_by_doi(c, "10.1038/nphoton.2017.93")
    assert c.calls[0][0] == f"{API}/doi:10.1038/nphoton.2017.93"
    assert r["openalex_id"] == "W2963000000" and r["publication_date"] == "2017-06-12"
    assert work_by_doi(FakeClient(lambda url, p: None), "10.1/x") is None


def test_count_citing_among_chunks_and_excludes_self():
    c = FakeClient(lambda url, p: {"meta": {"count": 2}, "results": []})
    n = count_citing_among(c, "W0", ["W0"] + [f"W{i}" for i in range(1, 151)], chunk=100)
    assert n == 4 and len(c.calls) == 2
    f = c.calls[0][1]["filter"]
    assert f.startswith("cites:W0,openalex:") and "W0|" not in f.split(",", 1)[1]
    assert len(f.split("openalex:")[1].split("|")) == 100


def test_count_links_outgoing_incoming_and_no_record():
    records = {"a": rec("W1", refs=["W2", "W9"]), "b": rec("W2"), "c": rec("W3"), "d": None}
    citing = {"W1": 0, "W2": 1, "W3": 0}    # one paper in the list cites W2

    def respond(url, p):
        wid = p["filter"].split(",")[0].split(":")[1]
        return {"meta": {"count": citing[wid]}}
    out = nb.count_links(FakeClient(respond), records)
    assert out["a"] == {"outgoing": 1, "incoming": 0, "total": 1}   # W9 is not in the list
    assert out["b"] == {"outgoing": 0, "incoming": 1, "total": 1}
    assert out["c"]["total"] == 0
    assert out["d"] == {"outgoing": 0, "incoming": 0, "total": 0}


def test_count_links_ignores_other_refs_with_the_same_record():
    records = {"a": rec("W1", refs=["W1"]), "b": rec("W1")}   # two refs resolve to one work
    out = nb.count_links(FakeClient(lambda url, p: {"meta": {"count": 0}}), records)
    assert out["a"]["total"] == 0 and out["b"]["total"] == 0


def test_resolve_record_prefers_doi_then_openalex_id():
    w = load("openalex_work.json")
    c = FakeClient(lambda url, p: None if "doi:" in url else w)
    r = nb.resolve_record(c, {"doi": "10.1/missing", "openalex_id": "W2963000000"})
    assert r["openalex_id"] == "W2963000000"
    assert c.calls[1][0] == f"{API}/W2963000000"
    assert nb.resolve_record(c, None) is None


def test_gate_keeps_only_title_matches():
    assert nb.gate({"levels": {"title": "high"}})
    assert nb.gate({"levels": {"title": "mid"}})
    assert nb.gate({"levels": {"title": "low"}}) is None
    assert nb.gate(None) is None


def test_is_recent():
    today = date(2026, 12, 19)
    assert nb.is_recent(rec("W", pub="2026-06-01"), today)
    assert not nb.is_recent(rec("W", pub="2025-12-01"), today)
    assert not nb.is_recent(None, today)
    assert not nb.is_recent({"publication_date": None}, today)


def test_flag_rule_and_recent_is_unknown():
    assert nb.flag(0, 3, False, max_links=0, max_cited=5)
    assert not nb.flag(1, 3, False, max_links=0, max_cited=5)
    assert not nb.flag(0, 30, False, max_links=0, max_cited=5)
    assert not nb.flag(0, 0, True, max_links=0, max_cited=5)
    assert not nb.flag(0, 0, False, max_links=-1, max_cited=5)


def test_choose_rule_respects_real_limit():
    rows = ([{"total": 3, "cited_by": 50, "recent": False}] * 18
            + [{"total": 0, "cited_by": 40, "recent": False}] * 2       # two lonely real papers
            + [{"total": 0, "cited_by": 0, "recent": False}] * 4)       # fakes
    is_fake = [False] * 20 + [True] * 4
    r = nb.choose_rule(rows, is_fake, [-1, 0, 1], [0, 10, 100], max_real_rate=0.05)
    assert r["fakes_caught"] == 4 and r["real_flagged"] == 0
    assert (r["max_links"], r["max_cited"]) == (0, 0)
    assert nb.choose_rule(rows, is_fake, [5], [10 ** 9], max_real_rate=0.0) is None
