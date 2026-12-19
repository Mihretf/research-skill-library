# scripts/run_eval.py
# Does Claude Code find planted anomalies better WITH the anomaly-detection skill
# than without it?
#
# Fair-test rules:
# - Each run gets a brand-new, empty sandbox folder in the system temp dir,
#   containing ONLY data/<task>.csv. The with_skill sandbox also gets
#   .claude/skills/anomaly-detection. That is the ONLY difference between the two.
#   both_skills gets anomaly-detection AND validate-data (eval v3: with vs
#   without validate-data = both_skills vs with_skill).
# - The answer keys live in ../eval-labels, outside the repo and outside every
#   sandbox, so the agent can't read them.
# - A fresh sandbox per run means nothing (files, memory) carries over between runs.
#
# For every run we save the full transcript and record:
#   whether it answered, rows flagged, hits, precision, recall,
#   whether it used the skill (Skill tool or detect.py), turns, time and cost.
#
# Usage (from research-skills, venv active):
#   python src/scripts/run_eval.py                       # full eval: 2 tasks x 2 conditions x 1 run, on Sonnet
#   python src/scripts/run_eval.py --tasks shared8 --runs 1 --conds with_skill   # quick smoke test
import argparse, glob, json, os, re, shutil, subprocess, sys, tempfile, time
from pathlib import Path
import pandas as pd

REPO = Path(__file__).resolve().parents[2]          # research-skills/
LABELS = REPO.parent / "eval-labels"
SKILL = REPO / ".claude" / "skills" / "anomaly-detection"
VALIDATE = REPO / ".claude" / "skills" / "validate-data"
OUT = REPO / "results" / "eval"
SANDBOX_ROOT = Path(tempfile.gettempdir()) / "anomaly-eval"

PROMPT = ("Find the anomalous rows in data/{t}.csv (about {n} may exist, or none). "
          "Explain briefly. End your answer with one line exactly like "
          "'ROWS: 12,40,77' listing row indices (0-based), or 'ROWS: none'.")
TOOLS = ["Bash", "Read", "Glob", "Grep", "Write", "Skill"]   # same for both conditions


def find_claude():
    # 1) a `claude` on PATH (the CLI install), else
    # 2) the copy bundled with the VS Code extension (newest version)
    path = shutil.which("claude")
    if path:
        return path
    found = sorted(glob.glob(str(Path.home() / ".vscode/extensions/anthropic.claude-code-*/resources/native-binary/claude*")))
    if found:
        return found[-1]
    raise SystemExit("Can't find the claude CLI. Install it (irm https://claude.ai/install.ps1 | iex) "
                     "or install the Claude Code VS Code extension.")


def make_sandbox(cond, task, run):
    box = SANDBOX_ROOT / f"{cond}_{task}_{run}_{int(time.time())}"
    (box / "data").mkdir(parents=True)
    shutil.copy(REPO / "data" / f"{task}.csv", box / "data" / f"{task}.csv")
    if cond in ("with_skill", "both_skills"):
        shutil.copytree(SKILL, box / ".claude" / "skills" / "anomaly-detection")
    if cond == "both_skills":
        shutil.copytree(VALIDATE, box / ".claude" / "skills" / "validate-data")
    return box


def load_truth(task):
    # labels are saved as <task>_labels.csv (older tasks) or <task>_labels.npy (eval v3)
    npy = LABELS / f"{task}_labels.npy"
    if npy.exists():
        import numpy as np
        return set(np.flatnonzero(np.load(npy)).tolist())
    return set(pd.read_csv(LABELS / f"{task}_labels.csv").iloc[:, 0].to_numpy().nonzero()[0].tolist())


def parse_transcript(lines):
    # stream-json = one JSON object per line. Collect every tool call, and the
    # final "result" line (answer text, turns, time, cost).
    calls, final = [], {}
    for line in lines:
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            continue
        if msg.get("type") == "assistant":
            for block in msg.get("message", {}).get("content", []):
                if block.get("type") == "tool_use":
                    calls.append({"tool": block.get("name"), "input": block.get("input", {})})
        elif msg.get("type") == "result":
            final = msg
    return calls, final


def score(answer, truth):
    m = re.findall(r"ROWS:\s*(.*)", answer)
    last = m[-1].strip() if m else "MISSING"
    rows = set() if last.lower().startswith(("none", "missing")) else {int(x) for x in re.findall(r"\d+", last)}
    hits = len(rows & truth)
    return {"answered": last != "MISSING", "n_flagged": len(rows), "hits": hits,
            "precision": hits / len(rows) if rows else None,
            "recall": hits / len(truth) if truth else None}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", nargs="+", default=["shared8", "shared3"])
    p.add_argument("--conds", nargs="+", default=["with_skill", "no_skill"])
    p.add_argument("--runs", type=int, default=1)
    p.add_argument("--timeout", type=int, default=900)
    p.add_argument("--expect", type=int, default=20,
                   help="the 'about N may exist' number in the prompt (20 for the synthetic tasks)")
    p.add_argument("--out", default="results/eval",
                   help="folder for transcripts and eval.csv (e.g. results/eval_v2)")
    args = p.parse_args()

    global OUT
    OUT = REPO / args.out
    claude = find_claude()
    OUT.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = str(Path(sys.executable).parent) + os.pathsep + env.get("PATH", "")
    # put THIS python (the venv, which has research_skills installed) first on PATH,
    # so `python` inside every sandbox is the same one, in both conditions
    print("claude:", claude)

    results = []
    for cond in args.conds:
        for t in args.tasks:
            truth = load_truth(t)
            for run in range(args.runs):
                box = make_sandbox(cond, t, run)
                start = time.time()
                try:
                    proc = subprocess.run(
                        [claude, "-p", PROMPT.format(t=t, n=args.expect),
                         "--model", "sonnet",
                         "--output-format", "stream-json", "--verbose",
                         "--no-session-persistence",
                         "--allowedTools", *TOOLS],
                        cwd=box, env=env, capture_output=True, text=True, encoding="utf-8",
                        timeout=args.timeout)
                    raw, error = proc.stdout or "", (proc.stderr or "").strip()[:300] or None
                except subprocess.TimeoutExpired as e:
                    raw, error = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or ""), "timeout"
                seconds = round(time.time() - start, 1)

                stem = f"{cond}_{t}_{run}"
                (OUT / f"{stem}.jsonl").write_text(raw, encoding="utf-8")   # full transcript
                calls, final = parse_transcript(raw.splitlines())
                answer = final.get("result", "")
                (OUT / f"{stem}_answer.txt").write_text(answer, encoding="utf-8")

                used_skill = any(c["tool"] == "Skill" or "detect.py" in json.dumps(c["input"]) for c in calls)
                row = {"condition": cond, "task": t, "run": run, **score(answer, truth),
                       "used_skill": used_skill,
                       "used_validate": any("validate" in json.dumps(c["input"]) for c in calls),
                       "n_tool_calls": len(calls),
                       "tools": ",".join(c["tool"] for c in calls),
                       "num_turns": final.get("num_turns"), "seconds": seconds,
                       "cost_usd": final.get("total_cost_usd"), "error": error}
                results.append(row)
                print({k: row[k] for k in ["condition", "task", "run", "hits", "n_flagged",
                                           "used_skill", "seconds", "cost_usd", "error"]}, flush=True)
                shutil.rmtree(box, ignore_errors=True)

    df = pd.DataFrame(results)
    df.to_csv(OUT / "eval.csv", index=False)
    summary = df.groupby(["task", "condition"]).agg(
        hits=("hits", "mean"), flagged=("n_flagged", "mean"), precision=("precision", "mean"),
        recall=("recall", "mean"), used_skill=("used_skill", "mean"),
        seconds=("seconds", "mean"), cost_usd=("cost_usd", "mean"))
    print(summary.round(2).to_string())
    print(f"\ntotal cost: ${df['cost_usd'].sum():.2f}   transcripts: {OUT}")


if __name__ == "__main__":
    main()
