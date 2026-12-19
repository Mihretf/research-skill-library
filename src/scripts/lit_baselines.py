"""Run verify v2 and v3 on one half of the benchmark and score them.

  python src/scripts/lit_baselines.py build      (tuning half; any number of runs)
  python src/scripts/lit_baselines.py test       (locked half; run once per method)

Outputs: results/lit_survey/baselines_<split>_<method>.json (raw per-reference
output) and results/lit_survey/baselines_<split>.csv (score table).
Answer key: ../eval-labels/lit_bench_truth.json (outside the repo).
"""
import argparse
import csv
import json
from collections import Counter

from research_skills.lit.baselines import check_v2, check_v3, is_flagged
from research_skills.lit.fetch import REPO_ROOT, CachedClient
from research_skills.lit.score import row, score, table

DATA = REPO_ROOT / "data" / "lit_bench"
RESULTS = REPO_ROOT / "results" / "lit_survey"
TRUTH = REPO_ROOT.parent / "eval-labels" / "lit_bench_truth.json"
METHODS = {"v2": check_v2, "v3": check_v3}


def false_alarm_breakdown(out, truth):
    """Why real papers were flagged, and how often the matched DOI was the right paper anyway."""
    fa = [o for o in out if truth[o["id"]]["label"] == "real" and is_flagged(o)]
    by = Counter("+".join(o["problems"]) for o in fa)
    right = sum((o.get("doi") or "").lower() == truth[o["id"]]["true"]["doi"] for o in fa)
    return {"real_false_alarms": len(fa), "by_problems": dict(by.most_common()),
            "matched_right_doi": right}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["build", "test"])
    args = p.parse_args()
    refs = json.loads((DATA / f"{args.split}.json").read_text(encoding="utf-8"))
    truth = json.loads(TRUTH.read_text(encoding="utf-8"))
    truth = {i: v for i, v in truth.items() if v["split"] == args.split}

    client = CachedClient()
    rows, alarms = [], {}
    for name, fn in METHODS.items():
        out = [fn(client, r) for r in refs]
        (RESULTS / f"baselines_{args.split}_{name}.json").write_text(
            json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
        rows.append(row(name, score({o["id"]: is_flagged(o) for o in out}, truth)))
        alarms[name] = false_alarm_breakdown(out, truth)
    (RESULTS / f"baselines_{args.split}_false_alarms.json").write_text(
        json.dumps(alarms, indent=2), encoding="utf-8")

    path = RESULTS / f"baselines_{args.split}.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(table(rows))
    print(f"saved {path}; network requests: {client.n_network}")


if __name__ == "__main__":
    main()
