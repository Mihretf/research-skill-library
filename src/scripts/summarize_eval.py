# scripts/summarize_eval.py
# Rescore every transcript in one or more eval folders against the answer keys in
# ../eval-labels, and print one table. Works even when a folder's eval.csv only
# holds the last batch, because it reads the saved transcripts directly.
#
# Usage: python src/scripts/summarize_eval.py results/eval_v1 results/eval_v2
#        add --agg to also print mean [min-max] per task over repeated runs
import json, sys
from pathlib import Path
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_eval import LABELS, parse_transcript, score   # same scoring as the eval itself

AGG = "--agg" in sys.argv
folders = [a for a in sys.argv[1:] if a != "--agg"]

rows = []
for folder in folders:
    for f in sorted(Path(folder).glob("*.jsonl")):
        cond, rest = f.stem.split("_skill_")
        task, run = rest.rsplit("_", 1)
        calls, final = parse_transcript(f.read_text(encoding="utf-8").splitlines())
        truth = set(pd.read_csv(LABELS / f"{task}_labels.csv").iloc[:, 0].to_numpy().nonzero()[0].tolist())
        rows.append({"version": Path(folder).name, "condition": f"{cond}_skill", "task": task,
                     "run": int(run), **score(final.get("result", ""), truth),
                     "used_skill": any(c["tool"] == "Skill" or "detect.py" in json.dumps(c["input"]) for c in calls),
                     "cost_usd": final.get("total_cost_usd"), "num_turns": final.get("num_turns")})

df = pd.DataFrame(rows)
cols = ["version", "condition", "task", "n_flagged", "hits", "precision", "recall", "used_skill", "cost_usd"]
print(df[cols].sort_values(["task", "condition", "version"]).round(2).to_string(index=False))

if AGG:
    def fmt(x):
        x = x.dropna()
        if x.empty:
            return "n/a"
        return f"{x.mean():.2f} [{x.min():.2f}-{x.max():.2f}]"
    print("\nmean [min-max] over runs (precision is n/a when nothing was flagged)")
    g = df.groupby(["version", "condition", "task"])
    agg = g.agg(runs=("run", "count")).join(
        g[["n_flagged", "hits", "precision", "recall", "cost_usd"]].agg(fmt))
    print(agg.reset_index().to_string(index=False))
