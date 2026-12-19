"""Check one claimed reference with Fellegi-Sunter scoring (the lit-survey skill's default).

The model is a small JSON file: per-level weights log(m/u) and a threshold,
both fitted on the BUILD half (see src/scripts/lit_export_model.py).
A reference is "ok" if its best candidate scores >= threshold, else "suspect".
"""
import json
from pathlib import Path

from . import fs
from .candidates import best_title_similarity, get_candidates

TOP_LEVEL = {f: levels[0] for f, levels in fs.FIELDS.items()}


def export_model(fs_params, method="fs_supervised"):
    """The parts of results/lit_survey/fs_params.json that checking needs."""
    return {"method": method,
            "threshold": fs_params["thresholds"][method],
            "weights": fs_params["weights"][method],
            "max_real_rate_on_build": fs_params["max_real_rate"]}


def load_model(path):
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    for f, levels in fs.FIELDS.items():
        missing = [l for l in levels if l not in m["weights"].get(f, {})]
        if missing:
            raise ValueError(f"model has no weight for {f}={missing}")
    return m


def check_ref(ref, cands, model):
    """Score a reference against its candidates. Pure: no network."""
    w, t = model["weights"], model["threshold"]
    vectors = [fs.compare(ref, c) for c in cands]
    score, i = fs.best_candidate(vectors, w)
    out = {**ref, "score": None if i is None else round(score, 3),
           "threshold": round(t, 3), "status": "ok" if score >= t else "suspect"}
    if i is None:
        out["problems"] = ["not_found"]
        return out
    c, v = cands[i], vectors[i]
    out["match"] = {"doi": c["doi"], "title": c["titles"][0] if c["titles"] else None,
                    "years": c["years"], "first_authors": c["first_authors"],
                    "title_similarity": round(best_title_similarity(ref["title"], c), 3)}
    out["levels"] = v
    out["problems"] = [f"{f}_{v[f]}" for f in ("title", "author", "year")
                       if v[f] not in (TOP_LEVEL[f], fs.MISSING)]
    return out


def check(client, ref, model):
    return check_ref(ref, get_candidates(client, ref), model)
