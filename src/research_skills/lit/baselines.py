"""Baselines: verify.py v2 (title search, best of top 5) and v3 (title + author query).

The matching rules are copied from .claude/skills/lit-survey/verify.py v2 on
purpose (plain lowercase SequenceMatcher, first listed author, Crossref
'issued' year), so the baseline numbers describe the script agents actually ran.
"""
from difflib import SequenceMatcher

from .crossref import search_raw

ROWS = 5
TITLE_MIN = 0.85


def _sim(a, b):
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def _hit(item):
    return {
        "found_title": (item.get("title") or [""])[0],
        "found_year": (item.get("issued", {}).get("date-parts") or [[None]])[0][0],
        "found_first_author": ((item.get("author") or [{}])[0]).get("family"),
        "doi": item.get("DOI"),
    }


def check(client, ref, use_author=False):
    """Status 'ok', 'suspect' or 'not_found' for one claimed reference."""
    items = search_raw(client, ref["title"], ref.get("first_author") if use_author else None, ROWS)
    if not items:
        return {**ref, "status": "not_found", "problems": ["not_found"]}
    best = max(items, key=lambda x: _sim(ref["title"], (x.get("title") or [""])[0]))
    hit = _hit(best)
    sim = _sim(ref["title"], hit["found_title"])
    problems = []
    if sim < TITLE_MIN:
        problems.append("title_mismatch")
    if ref.get("year") and hit["found_year"] != ref["year"]:
        problems.append("year_mismatch")
    if ref.get("first_author") and (hit["found_first_author"] or "").lower() != ref["first_author"].lower():
        problems.append("author_mismatch")
    return {**ref, **hit, "title_similarity": round(sim, 3),
            "status": "ok" if not problems else "suspect", "problems": problems}


def check_v2(client, ref):
    return check(client, ref, use_author=False)


def check_v3(client, ref):
    return check(client, ref, use_author=True)


def is_flagged(result):
    return result["status"] != "ok"
