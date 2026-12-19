import argparse
import json
from difflib import SequenceMatcher

import requests


def lookup(title):
    r = requests.get("https://api.crossref.org/works",
                     params={"query.bibliographic": title, "rows": 1}, timeout=20)
    items = r.json()["message"]["items"]
    if not items:
        return None
    it = items[0]
    return {
        "found_title": (it.get("title") or [""])[0],
        "found_year": (it.get("issued", {}).get("date-parts") or [[None]])[0][0],
        "found_first_author": ((it.get("author") or [{}])[0]).get("family"),
        "doi": it.get("DOI"),
    }


def check(ref):
    hit = lookup(ref["title"])
    if hit is None:
        return {**ref, "status": "not_found"}
    sim = SequenceMatcher(None, ref["title"].lower(), hit["found_title"].lower()).ratio()
    problems = []
    if sim < 0.85: problems.append("title_mismatch")
    if ref.get("year") and hit["found_year"] != ref["year"]: problems.append("year_mismatch")
    if ref.get("first_author") and (hit["found_first_author"] or "").lower() != ref["first_author"].lower():
        problems.append("author_mismatch")
    return {**ref, **hit, "title_similarity": round(sim, 2),
            "status": "ok" if not problems else "suspect", "problems": problems}


def main():
    p = argparse.ArgumentParser(description="Check citations exist and match Crossref.")
    p.add_argument("refs_json")
    args = p.parse_args()
    refs = json.load(open(args.refs_json, encoding="utf-8"))
    print(json.dumps([check(r) for r in refs], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()