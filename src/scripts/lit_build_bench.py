"""Build the fake-citation benchmark (Phase 1, steps 1-3).

Outputs
  data/lit_bench/build.json  half the references: id, title, year, first_author
  data/lit_bench/test.json   the other half (locked: score once per method)
  ../eval-labels/lit_bench/real.json          all pulled OpenAlex records (+ Crossref DOI
                                              info); outside the repo because comparing it
                                              with build/test would reveal the fakes
  ../eval-labels/lit_bench_truth.json         id -> label + true record (outside the repo)
  ../eval-labels/lit_invented_check.json      title-similarity check of invented titles

Invented titles are read from ../eval-labels/lit_invented_candidates.json so
they never sit in the repo. All API responses are cached in data/lit_bench/cache/.
"""
import json
import random
from pathlib import Path

from research_skills.lit import bench, crossref, openalex
from research_skills.lit.fetch import REPO_ROOT, CachedClient
from research_skills.lit.text import (family_from_display, normalize, resolve_first_author,
                                      title_similarity)

OUT = REPO_ROOT / "data" / "lit_bench"
LABELS = REPO_ROOT.parent / "eval-labels"
QUERIES = ["photonic neural network", "optical neural network", "neuromorphic photonics"]
FILTER = "publication_year:1990-2025,has_doi:true,has_abstract:true,is_paratext:false"
KEEP_TYPES = {"article", "review", "conference-paper", "book-chapter", "preprint"}
N_POOL = 250          # 200 stay real, 50 become wrong-year / wrong-author sources
N_PER_FAKE = 25
INVENTED_MAX_SIM = 0.7
SEED = 0


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def candidates_in_order(client):
    """Round-robin over the relevance-ranked query results, deduplicated by DOI and title."""
    lists = []
    for q in QUERIES:
        recs = []
        for page in (1, 2):
            got, _ = openalex.search_works(client, q, FILTER, per_page=200, page=page)
            recs += got
        lists.append([r for r in recs if r["doi"] and r["abstract"] and r["year"]
                      and r["first_author"] and r["title"] and r["type"] in KEEP_TYPES])
    out, dois, titles = [], set(), set()
    for rank in range(max(map(len, lists))):
        for lst in lists:
            if rank < len(lst):
                r = lst[rank]
                t = normalize(r["title"])
                if r["doi"] not in dois and t not in titles:
                    out.append(r)
                    dois.add(r["doi"])
                    titles.add(t)
    return out


def add_crossref(client, rec):
    """Attach the Crossref record for the DOI and reconcile the first author.
    Returns None if OpenAlex and Crossref disagree on the first author."""
    cr = crossref.work_by_doi(client, rec["doi"])
    if cr and not cr["first_author"]:   # first listed author has no family name (e.g. an organization)
        return None
    name = resolve_first_author(rec["first_author"], cr["first_author"] if cr else None)
    if name is None:
        return None
    rec["crossref"] = cr
    rec["first_author_openalex"] = rec["first_author"]
    rec["first_author"] = name
    if not rec["venue"] and cr:
        rec["venue"] = cr["venue"]
    return rec


def pull_pool(client):
    pool, dropped = [], []
    for r in candidates_in_order(client):
        if len(pool) == N_POOL:
            break
        got = add_crossref(client, r)
        (pool if got else dropped).append(got or r)
    return pool, dropped


def check_invented(client, title):
    hits = [h["title"] for h in crossref.search(client, title, rows=5)]
    hits += [h["title"] for h in openalex.title_search(client, title, rows=5)]
    sims = [(title_similarity(title, h), h) for h in hits if h]
    best = max(sims, default=(0.0, None))
    return {"title": title, "best_similarity": round(best[0], 3), "best_match": best[1],
            "ok": best[0] < INVENTED_MAX_SIM}


def main():
    client = CachedClient()
    pool, dropped = pull_pool(client)
    print(f"pool: {len(pool)} records; dropped for first-author conflict: {len(dropped)}")
    for r in dropped:
        print(f"   dropped {r['doi']}: OpenAlex {r['first_author']!r}")
    dump(LABELS / "lit_bench" / "real.json", pool)

    rng = random.Random(SEED)
    confirmed = [r for r in pool if r["crossref"]]   # fake sources need a confirmed true record
    sources = rng.sample(confirmed, 2 * N_PER_FAKE)
    src_ids = {r["openalex_id"] for r in sources}
    real = [r for r in pool if r["openalex_id"] not in src_ids]
    names = [r["first_author"] for r in pool]

    entries = [{"label": "real", "claim": bench.claim(r), "true": r} for r in real]
    for r in sources[:N_PER_FAKE]:
        c = bench.make_wrong_year(r, rng, forbidden=r["crossref"]["all_years"])
        entries.append({"label": "wrong_year", "claim": c, "true": r})
    for r in sources[N_PER_FAKE:]:
        true_fams = r["crossref"]["author_families"] + [family_from_display(a) for a in r["authors"]]
        c = bench.make_wrong_author(r, names, rng, true_families=true_fams)
        entries.append({"label": "wrong_author", "claim": c, "true": r})

    candidates = json.loads((LABELS / "lit_invented_candidates.json").read_text(encoding="utf-8"))
    checks = [check_invented(client, t) for t in candidates]
    dump(LABELS / "lit_invented_check.json", checks)
    passed = [c["title"] for c in checks if c["ok"]]
    if len(passed) < N_PER_FAKE:
        raise SystemExit(f"only {len(passed)} invented titles pass; write more candidates")
    donors = rng.sample(real, N_PER_FAKE)
    for title, d in zip(passed[:N_PER_FAKE], donors):
        entries.append({"label": "invented", "claim": bench.make_invented(d, title),
                        "true": None, "year_author_from": d["openalex_id"]})

    flat = [{**e["claim"], "label": e["label"], "_e": e} for e in entries]
    build, test = bench.stratified_split(flat, seed=SEED)   # each fake type split evenly
    truth = {}
    for split, half in (("build", build), ("test", test)):
        for f in half:
            e = f["_e"]
            truth[f["id"]] = {"label": e["label"], "split": split, "claim": e["claim"],
                              "true": e["true"], **({"year_author_from": e["year_author_from"]}
                                                    if "year_author_from" in e else {})}
    dump(OUT / "build.json", [bench.public(f) for f in build])
    dump(OUT / "test.json", [bench.public(f) for f in test])
    dump(LABELS / "lit_bench_truth.json", truth)

    for split, half in (("build", build), ("test", test)):
        counts = {k: sum(truth[f["id"]]["label"] == k for f in half) for k in bench.LABELS}
        print(split, len(half), counts)
    print(f"invented passing: {len(passed)}/{len(candidates)}; network requests: {client.n_network}")


if __name__ == "__main__":
    main()
