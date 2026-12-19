"""Crossref: look up a DOI or search by title (and optionally author)."""
from urllib.parse import quote

API = "https://api.crossref.org/works"


def _year(item, key):
    parts = (item.get(key) or {}).get("date-parts") or [[None]]
    return parts[0][0] if parts and parts[0] else None


def parse_item(it):
    """Flat record from a Crossref work item."""
    authors = it.get("author") or []
    first = next((a for a in authors if a.get("sequence") == "first"), authors[0] if authors else {})
    years = {_year(it, k) for k in ("issued", "published-print", "published-online", "published")}
    return {
        "title": (it.get("title") or [""])[0],
        "year": _year(it, "issued"),
        "all_years": sorted(y for y in years if y),
        "first_author": first.get("family"),
        "author_families": [a.get("family") or a.get("name") or "" for a in authors],
        "venue": (it.get("container-title") or [None])[0],
        "doi": (it.get("DOI") or "").lower() or None,
    }


def work_by_doi(client, doi):
    """Parsed record for a DOI, or None if Crossref does not know it."""
    data = client.get_json(f"{API}/{quote(doi, safe='/')}")
    return parse_item(data["message"]) if data else None


def search_raw(client, title, author=None, rows=5):
    params = {"query.bibliographic": title, "rows": rows}
    if author:
        params["query.author"] = author
    data = client.get_json(API, params)
    return (data or {}).get("message", {}).get("items", [])


def search(client, title, author=None, rows=5):
    return [parse_item(it) for it in search_raw(client, title, author, rows)]
