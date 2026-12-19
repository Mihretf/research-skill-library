"""Fellegi-Sunter record linkage for claimed references.

Each (claim, candidate) pair becomes a comparison vector of discrete clue
levels. A level's weight is log(m/u): m = P(level | candidate is the claimed
paper), u = P(level | candidate is a different paper). A pair's score is the
sum of its weights; a reference's score is its best candidate's score.
Missing clues (no year, no author on the candidate) add nothing.
"""
import math
from difflib import SequenceMatcher

from .candidates import best_title_similarity
from .text import normalize

FIELDS = {
    "title": ("high", "mid", "low"),
    "author": ("exact", "fuzzy", "no"),
    "year": ("exact", "near", "off"),
    "venue": ("yes", "no"),
}
MISSING = "missing"


def title_level(sim):
    return "high" if sim >= 0.95 else "mid" if sim >= 0.85 else "low"


def author_level(claimed, names):
    c = normalize(claimed)
    names = [normalize(n) for n in names if n]
    if not c or not names:
        return MISSING
    if c in names:
        return "exact"
    for n in names:
        if n.endswith(" " + c) or c.endswith(" " + n) or SequenceMatcher(None, c, n).ratio() >= 0.8:
            return "fuzzy"
    return "no"


def year_level(claimed, years):
    if not claimed or not years:
        return MISSING
    gap = min(abs(claimed - y) for y in years)
    return "exact" if gap == 0 else "near" if gap == 1 else "off"


def compare(ref, cand):
    """Comparison vector for one claim and one candidate."""
    return {
        "title": title_level(best_title_similarity(ref["title"], cand)),
        "author": author_level(ref.get("first_author"), cand["first_authors"]),
        "year": year_level(ref.get("year"), cand["years"]),
        "venue": "yes" if cand.get("venue") else "no",
    }


def _estimate(vectors, weights, alpha):
    """Weighted level frequencies per field, add-alpha smoothed."""
    probs = {}
    for f, levels in FIELDS.items():
        counts = {l: alpha for l in levels}
        for v, w in zip(vectors, weights):
            if v[f] != MISSING:
                counts[v[f]] += w
        total = sum(counts.values())
        probs[f] = {l: counts[l] / total for l in levels}
    return probs


def fit_supervised(vectors, is_match, alpha=1.0):
    """m from pairs labelled match, u from pairs labelled non-match."""
    m = _estimate(vectors, [1.0 if y else 0.0 for y in is_match], alpha)
    u = _estimate(vectors, [0.0 if y else 1.0 for y in is_match], alpha)
    p = sum(map(bool, is_match)) / len(is_match)
    return {"m": m, "u": u, "p": p}


def _log_lik(v, probs):
    return sum(math.log(probs[f][v[f]]) for f in FIELDS if v[f] != MISSING)


def posterior(v, params):
    """P(match | comparison vector) under the two-class model."""
    lm = math.log(params["p"]) + _log_lik(v, params["m"])
    lu = math.log(1 - params["p"]) + _log_lik(v, params["u"])
    top = max(lm, lu)
    return math.exp(lm - top) / (math.exp(lm - top) + math.exp(lu - top))


def _init_params(p):
    """Start EM with m favouring agreement and u favouring disagreement."""
    m, u = {}, {}
    for f, levels in FIELDS.items():
        n = len(levels)
        m[f] = {l: (0.7 if i == 0 else 0.3 / (n - 1)) for i, l in enumerate(levels)}
        u[f] = {l: (0.7 if i == n - 1 else 0.3 / (n - 1)) for i, l in enumerate(levels)}
    return {"m": m, "u": u, "p": p}


def fit_em(vectors, p_init=0.2, alpha=0.5, n_iter=500, tol=1e-9):
    """Unsupervised Fellegi-Sunter: EM over a latent match indicator."""
    params = _init_params(p_init)
    prev = None
    for it in range(n_iter):
        g = [posterior(v, params) for v in vectors]
        params = {"m": _estimate(vectors, g, alpha),
                  "u": _estimate(vectors, [1 - x for x in g], alpha),
                  "p": min(max(sum(g) / len(g), 1e-6), 1 - 1e-6)}
        ll = sum(math.log(params["p"] * math.exp(_log_lik(v, params["m"]))
                          + (1 - params["p"]) * math.exp(_log_lik(v, params["u"]))) for v in vectors)
        if prev is not None and abs(ll - prev) < tol:
            break
        prev = ll
    params["iterations"] = it + 1
    params["log_likelihood"] = ll
    return params


def weights(params):
    """log(m/u) for every field and level."""
    return {f: {l: math.log(params["m"][f][l] / params["u"][f][l]) for l in levels}
            for f, levels in FIELDS.items()}


def pair_score(v, w):
    return sum(w[f][v[f]] for f in FIELDS if v[f] != MISSING)


def best_candidate(vectors, w):
    """(best score, index) over a reference's candidates; (-inf, None) if there are none."""
    if not vectors:
        return float("-inf"), None
    scores = [pair_score(v, w) for v in vectors]
    i = max(range(len(scores)), key=scores.__getitem__)
    return scores[i], i


def tradeoff(scores, is_fake):
    """Trade-off curve. Each point: threshold t (flag if score < t), fakes caught, real flagged.
    Thresholds sit halfway between consecutive distinct scores."""
    finite = sorted({s for s in scores if s != float("-inf")})
    cuts = [finite[0] - 1.0] if finite else [0.0]
    cuts += [(a + b) / 2 for a, b in zip(finite, finite[1:])]
    cuts += [finite[-1] + 1.0] if finite else []
    n_fake = sum(is_fake)
    n_real = len(is_fake) - n_fake
    points = []
    for t in cuts:
        flagged = [s < t for s in scores]
        caught = sum(f and y for f, y in zip(flagged, is_fake))
        real = sum(f and not y for f, y in zip(flagged, is_fake))
        points.append({"threshold": t, "fakes_caught": caught, "fakes_total": n_fake,
                       "real_flagged": real, "real_total": n_real})
    return points


def choose_threshold(scores, is_fake, max_real_rate=0.05):
    """Most fakes caught with real flagged <= max_real_rate; ties -> fewer real flagged."""
    points = tradeoff(scores, is_fake)
    ok = [p for p in points if p["real_flagged"] <= max_real_rate * p["real_total"]]
    return max(ok, key=lambda p: (p["fakes_caught"], -p["real_flagged"]))
