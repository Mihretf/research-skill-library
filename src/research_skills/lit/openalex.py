"""OpenAlex: fetch works and turn them into flat records."""
from .text import family_from_display

API = "https://api.openalex.org/works"


def short_id(url):
    """'https://openalex.org/W123' -> 'W123'."""
    return (url or "").rstrip("/").rsplit("/", 1)[-1]


def clean_doi(doi):
    """'https://doi.org/10.1/ABC' -> '10.1/abc' (DOIs are case-insensitive)."""
    if not doi:
        return None
    d = doi.strip().lower()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if d.startswith(prefix):
            d = d[len(prefix):]
    return d or None


def rebuild_abstract(inverted):
    """OpenAlex stores abstracts as {word: [positions]}; put the words back in order."""
    if not inverted:
        return ""
    slots = {}
    for word, positions in inverted.items():
        for p in positions:
            slots[p] = word
    return " ".join(slots[i] for i in sorted(slots))


def parse_work(w):
    """Flat record with the fields the benchmark needs."""
    authors = [a.get("author", {}).get("display_name") or a.get("raw_author_name") or ""
               for a in w.get("authorships") or []]
    src = ((w.get("primary_location") or {}).get("source") or {})
    return {
        "openalex_id": short_id(w.get("id")),
        "doi": clean_doi(w.get("doi")),
        "title": w.get("title") or w.get("display_name") or "",
        "year": w.get("publication_year"),
        "publication_date": w.get("publication_date"),
        "first_author": family_from_display(authors[0]) if authors else "",
        "authors": authors,
        "venue": src.get("display_name"),
        "type": w.get("type"),
        "abstract": rebuild_abstract(w.get("abstract_inverted_index")),
        "referenced_works": [short_id(r) for r in w.get("referenced_works") or []],
        "cited_by_count": w.get("cited_by_count", 0),
    }


def search_works(client, search, filters, per_page=200, page=1, sort=None):
    """One page of a full-text search. Returns (records, total count)."""
    params = {"search": search, "filter": filters, "per_page": per_page, "page": page}
    if sort:
        params["sort"] = sort
    data = client.get_json(API, params)
    return [parse_work(w) for w in data["results"]], data["meta"]["count"]


def title_search(client, title, rows=5):
    """Top hits for a title query (used to confirm invented titles match nothing)."""
    data = client.get_json(API, {"search": title, "per_page": rows})
    return [parse_work(w) for w in (data or {}).get("results", [])]


def work_by_doi(client, doi):
    """Parsed OpenAlex record for a DOI, or None if OpenAlex does not know it."""
    data = client.get_json(f"{API}/doi:{doi}")
    return parse_work(data) if data else None


def count_citing_among(client, work_id, among_ids, chunk=100):
    """How many of among_ids cite work_id (OpenAlex filter cites:, OR-lists of <= 100 ids)."""
    among = sorted(set(among_ids) - {work_id})
    total = 0
    for i in range(0, len(among), chunk):
        part = among[i:i + chunk]
        data = client.get_json(API, {"filter": f"cites:{work_id},openalex:{'|'.join(part)}",
                                     "per_page": 1})
        total += (data or {}).get("meta", {}).get("count", 0)
    return total
