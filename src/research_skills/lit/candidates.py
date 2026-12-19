"""Candidate records for a claimed reference: Crossref + OpenAlex, merged by DOI."""
from . import crossref, openalex
from .text import family_from_display, normalize, title_similarity

K = 5


def from_crossref(rec):
    return {
        "key": rec["doi"] or "cr:" + normalize(rec["title"]),
        "doi": rec["doi"],
        "titles": [rec["title"]] if rec["title"] else [],
        "years": list(rec["all_years"]) or ([rec["year"]] if rec["year"] else []),
        "first_authors": [rec["first_author"]] if rec["first_author"] else [],
        "venue": rec["venue"],
        "openalex_id": None,
        "cited_by_count": None,
        "referenced_works": None,
        "sources": ["crossref"],
    }


def from_openalex(rec):
    fa = family_from_display(rec["authors"][0]) if rec["authors"] else ""
    return {
        "key": rec["doi"] or "oa:" + rec["openalex_id"],
        "doi": rec["doi"],
        "titles": [rec["title"]] if rec["title"] else [],
        "years": [rec["year"]] if rec["year"] else [],
        "first_authors": [fa] if fa else [],
        "venue": rec["venue"],
        "openalex_id": rec["openalex_id"],
        "cited_by_count": rec["cited_by_count"],
        "referenced_works": rec["referenced_works"],
        "sources": ["openalex"],
    }


def merge(a, b):
    """Two views of the same DOI: keep every title, year and first-author spelling."""
    out = dict(a)
    for f in ("titles", "years", "first_authors", "sources"):
        out[f] = list(dict.fromkeys(a[f] + b[f]))
    out["years"] = sorted(out["years"])
    for f in ("venue", "openalex_id", "cited_by_count", "referenced_works"):
        out[f] = a[f] if a[f] is not None else b[f]
    return out


def best_title_similarity(title, cand):
    return max((title_similarity(title, t) for t in cand["titles"]), default=0.0)


def combine(title, cr_recs, oa_recs, k=K):
    """Merge both result lists by DOI and keep the k most title-similar candidates."""
    merged = {}
    for c in [from_crossref(r) for r in cr_recs] + [from_openalex(r) for r in oa_recs]:
        merged[c["key"]] = merge(merged[c["key"]], c) if c["key"] in merged else c
    ranked = sorted(merged.values(), key=lambda c: -best_title_similarity(title, c))
    return ranked[:k]


def get_candidates(client, ref, k=K):
    cr = crossref.search(client, ref["title"], ref.get("first_author"), rows=K)
    oa = openalex.title_search(client, ref["title"], rows=K)
    return combine(ref["title"], cr, oa, k)
