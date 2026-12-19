import pytest

from research_skills.lit.score import row, score, table

TRUTH = {
    "r1": "real", "r2": "real", "r3": {"label": "real"}, "r4": "real",
    "y1": "wrong_year", "y2": {"label": "wrong_year", "true": {}},
    "a1": "wrong_author",
    "i1": "invented", "i2": "invented",
}


def test_score_counts_per_type():
    flags = {"r1": True, "r2": False, "r3": False, "r4": False,
             "y1": True, "y2": False, "a1": True, "i1": True, "i2": True}
    s = score(flags, TRUTH)
    assert s["real"] == {"flagged": 1, "total": 4}
    assert s["wrong_year"] == {"flagged": 1, "total": 2}
    assert s["wrong_author"] == {"flagged": 1, "total": 1}
    assert s["invented"] == {"flagged": 2, "total": 2}
    assert s["all_fakes"] == {"flagged": 4, "total": 5}


def test_score_rejects_mismatched_ids():
    with pytest.raises(KeyError):
        score({"zz": True}, TRUTH)
    with pytest.raises(KeyError):
        score({"r1": True}, TRUTH)


def test_row_and_table():
    flags = {k: k.startswith(("y", "a", "i")) for k in TRUTH}
    r = row("perfect", score(flags, TRUTH))
    assert r["all_fakes_rate"] == 1.0 and r["real_flag_rate"] == 0.0
    assert r["wrong_year_caught"] == 2 and r["real_total"] == 4
    md = table([r])
    assert "| perfect | 2/2 | 1/1 | 2/2 | 5/5 | 0/4 (0%) |" in md


def test_row_handles_empty_type():
    s = score({"r1": True}, {"r1": "real"})
    r = row("m", s)
    assert r["invented_rate"] is None and r["real_flag_rate"] == 1.0
