import json

import pytest
from lit_fixtures import FakeClient, load

from research_skills.lit.candidates import from_crossref
from research_skills.lit.check import check, check_ref, export_model, load_model
from research_skills.lit.crossref import parse_item
from research_skills.lit.fetch import REPO_ROOT

W = {"title": {"high": 3.5, "mid": -0.9, "low": -4.6},
     "author": {"exact": 1.5, "fuzzy": -0.7, "no": -4.4},
     "year": {"exact": 1.9, "near": -3.1, "off": -4.1},
     "venue": {"yes": 0.0, "no": -0.4}}
MODEL = {"method": "fs_supervised", "threshold": 4.0, "weights": W}
TITLE = "Deep learning with coherent nanophotonic circuits"


def cand():
    return from_crossref(parse_item(load("crossref_work.json")["message"]))


def ref(**kw):
    return {"title": TITLE, "year": 2017, "first_author": "Shen", **kw}


def test_exact_match_is_ok():
    out = check_ref(ref(), [cand()], MODEL)
    assert out["status"] == "ok" and out["problems"] == []
    assert out["match"]["doi"] == "10.1038/nphoton.2017.93"
    assert out["score"] == pytest.approx(3.5 + 1.5 + 1.9 + 0.0, abs=1e-3)


def test_wrong_year_and_author_are_suspect_and_named():
    assert check_ref(ref(year=2016), [cand()], MODEL)["problems"] == ["year_near"]
    out = check_ref(ref(year=2013, first_author="Smith"), [cand()], MODEL)
    assert out["status"] == "suspect"
    assert out["problems"] == ["author_no", "year_off"]


def test_no_candidates_is_suspect_not_found():
    out = check_ref(ref(), [], MODEL)
    assert out["status"] == "suspect" and out["problems"] == ["not_found"] and out["score"] is None


def test_missing_year_adds_nothing():
    out = check_ref(ref(year=None), [cand()], MODEL)
    assert out["levels"]["year"] == "missing" and "year_missing" not in out["problems"]


def test_check_fetches_candidates_through_client():
    def respond(url, params):
        if "crossref" in url:
            return {"message": {"items": [load("crossref_work.json")["message"]]}}
        return {"results": []}
    client = FakeClient(respond)
    assert check(client, ref(), MODEL)["status"] == "ok"
    assert client.calls   # went through the injected client, not the network


def test_export_model_takes_one_method():
    params = {"max_real_rate": 0.05, "thresholds": {"fs_supervised": 4.2, "fs_em": 6.8},
              "weights": {"fs_supervised": W, "fs_em": {}}}
    m = export_model(params)
    assert m["threshold"] == 4.2 and m["weights"] == W and m["method"] == "fs_supervised"


def test_load_model_rejects_missing_weights(tmp_path):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"threshold": 1, "weights": {**W, "year": {"exact": 1}}}), encoding="utf-8")
    with pytest.raises(ValueError):
        load_model(p)


def test_skill_model_matches_build_fit():
    m = load_model(REPO_ROOT / ".claude" / "skills" / "lit-survey" / "fs_model.json")
    params = json.loads((REPO_ROOT / "results" / "lit_survey" / "fs_params.json").read_text(encoding="utf-8"))
    assert m["threshold"] == params["thresholds"]["fs_supervised"]
    assert m["weights"] == params["weights"]["fs_supervised"]
