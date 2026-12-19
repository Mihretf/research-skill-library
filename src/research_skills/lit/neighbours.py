"""Citation neighbours: does a reference's record link to the other papers in the list?

A real paper in a focused reading list usually cites, or is cited by, some of
the others. A reference with no record has no neighbours at all.
"""
from datetime import date, timedelta

from . import openalex

PASS_TITLE_LEVELS = ("high", "mid")   # title similarity >= 0.85


def resolve_record(client, best):
    """OpenAlex record for a best candidate (dict with doi, openalex_id), or None."""
    if not best:
        return None
    if best.get("doi"):
        rec = openalex.work_by_doi(client, best["doi"])
        if rec:
            return rec
    if best.get("openalex_id"):
        data = client.get_json(f"{openalex.API}/{best['openalex_id']}")
        return openalex.parse_work(data) if data else None
    return None


def gate(best):
    """Title-gated: keep the candidate as the reference's record only if titles agree."""
    return best if best and (best.get("levels") or {}).get("title") in PASS_TITLE_LEVELS else None


def count_links(client, records):
    """records: {ref_id: OpenAlex record or None}. Links to OTHER references' records.
    Returns {ref_id: {"outgoing", "incoming", "total"}}."""
    ids = {r: rec["openalex_id"] for r, rec in records.items() if rec}
    out = {}
    for r, rec in records.items():
        if not rec:
            out[r] = {"outgoing": 0, "incoming": 0, "total": 0}
            continue
        others = {w for o, w in ids.items() if o != r and w != rec["openalex_id"]}
        outgoing = len(set(rec["referenced_works"]) & others)
        incoming = openalex.count_citing_among(client, rec["openalex_id"], others) if others else 0
        out[r] = {"outgoing": outgoing, "incoming": incoming, "total": outgoing + incoming}
    return out


def is_recent(rec, today, days=365):
    """Published within the last `days` days: too new to have neighbours yet."""
    if not rec or not rec.get("publication_date"):
        return False
    return date.fromisoformat(rec["publication_date"]) > today - timedelta(days=days)


def flag(total_links, cited_by, recent, max_links, max_cited):
    """Suspect if it has at most max_links in-list links and at most max_cited
    citations overall; recent records are 'unknown', never flagged."""
    return (not recent) and total_links <= max_links and cited_by <= max_cited


def choose_rule(rows, is_fake, links_grid, cited_grid, max_real_rate=0.05):
    """rows: dicts with total, cited_by, recent. Best (L, C) under the real-flagged limit:
    most fakes caught, then fewest real flagged, then the smallest L and C."""
    n_real = len(is_fake) - sum(is_fake)
    best = None
    for L in links_grid:
        for C in cited_grid:
            flags = [flag(r["total"], r["cited_by"], r["recent"], L, C) for r in rows]
            caught = sum(f and y for f, y in zip(flags, is_fake))
            real = sum(f and not y for f, y in zip(flags, is_fake))
            if real > max_real_rate * n_real:
                continue
            key = (caught, -real, -L, -C)
            if best is None or key > best[0]:
                best = (key, {"max_links": L, "max_cited": C, "fakes_caught": caught,
                              "fakes_total": sum(is_fake), "real_flagged": real, "real_total": n_real})
    return best[1] if best else None
