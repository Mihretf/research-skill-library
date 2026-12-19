"""Build the fake-citation benchmark: corrupt copies of real records, shuffle, split."""
import random

from .text import normalize

PUBLIC_FIELDS = ("id", "title", "year", "first_author")
LABELS = ("real", "wrong_year", "wrong_author", "invented")


def claim(rec):
    """What an agent would write down for a reference."""
    return {"title": rec["title"], "year": rec["year"], "first_author": rec["first_author"]}


def make_wrong_year(rec, rng, forbidden=(), max_year=2025):
    """Shift the year by +-1..3, avoiding any year the paper really carries
    (print vs online dates) and years after max_year."""
    bad = set(forbidden) | {rec["year"]}
    options = [rec["year"] + s for s in (-3, -2, -1, 1, 2, 3)
               if rec["year"] + s not in bad and rec["year"] + s <= max_year]
    if not options:
        raise ValueError(f"no valid year shift for {rec['year']}")
    return {**claim(rec), "year": rng.choice(options)}


def make_wrong_author(rec, name_pool, rng, true_families=()):
    """Swap the first author for another paper's first author who is not on this paper."""
    taken = {normalize(n) for n in true_families} | {normalize(rec["first_author"])}
    options = sorted({n for n in name_pool if n and normalize(n) not in taken})
    if not options:
        raise ValueError("no author to swap in")
    return {**claim(rec), "first_author": rng.choice(options)}


def make_invented(rec, title):
    """Invented title, keeping a real paper's year and first author."""
    return {**claim(rec), "title": title}


def shuffle_split(entries, seed=0):
    """Shuffle with a fixed seed, assign ids in shuffled order, split 50/50.
    Ids carry no information about the label."""
    items = list(entries)
    random.Random(seed).shuffle(items)
    width = len(str(len(items)))
    for i, e in enumerate(items, 1):
        e["id"] = f"ref{i:0{width}d}"
    half = (len(items) + 1) // 2
    return items[:half], items[half:]


def stratified_split(entries, label_key="label", seed=0):
    """Shuffle with a fixed seed, assign ids in shuffled order, then split each
    label 50/50. For odd-sized labels the extra item alternates between build
    and test, so the halves stay as equal in size as possible.
    Returns (build, test), each sorted by id."""
    items = list(entries)
    random.Random(seed).shuffle(items)
    width = len(str(len(items)))
    for i, e in enumerate(items, 1):
        e["id"] = f"ref{i:0{width}d}"
    build, test = [], []
    extra_to_build = True
    for lab in sorted({e[label_key] for e in items}):
        group = [e for e in items if e[label_key] == lab]
        n_build = len(group) // 2
        if len(group) % 2:
            n_build += extra_to_build
            extra_to_build = not extra_to_build
        build += group[:n_build]
        test += group[n_build:]
    key = lambda e: e["id"]
    return sorted(build, key=key), sorted(test, key=key)


def public(entry):
    return {k: entry[k] for k in PUBLIC_FIELDS}
