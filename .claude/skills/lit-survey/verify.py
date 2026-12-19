# verify.py (v3): check that claimed references exist and match their record.
#   default (--method fs): Fellegi-Sunter evidence scoring. Candidates come from Crossref and
#     OpenAlex, merged by DOI; title, first author, year and venue each add a weight fitted on
#     a labelled benchmark (fs_model.json, next to this file). ok if score >= threshold.
#   --method v2: the old rule (best of 5 Crossref hits; title >= 0.85, same year, same author).
# Input: a JSON list of {"title", "year", "first_author"}. Prints one JSON list.
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
try:
    import research_skills  # noqa: F401
except ImportError:          # not installed: use the repo's src/ folder
    sys.path.insert(0, str(HERE.parents[2] / "src"))

from research_skills.lit import baselines
from research_skills.lit.check import check, load_model
from research_skills.lit.fetch import CachedClient

MODEL = HERE / "fs_model.json"


def main():
    p = argparse.ArgumentParser(description="Check citations exist and match Crossref/OpenAlex.")
    p.add_argument("refs_json")
    p.add_argument("--method", choices=("fs", "v2"), default="fs")
    args = p.parse_args()
    refs = json.loads(Path(args.refs_json).read_text(encoding="utf-8"))
    client = CachedClient()   # polite: <= 5 requests/s, cached, no contact details sent
    if args.method == "v2":
        out = [baselines.check_v2(client, r) for r in refs]
    else:
        model = load_model(MODEL)
        out = [check(client, r, model) for r in refs]
    sys.stdout.reconfigure(encoding="utf-8")   # Windows would write cp1252 when redirected
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
