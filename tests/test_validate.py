import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT = Path(__file__).parent.parent / ".claude/skills/validate-data/validate.py"


def run(df, tmp_path):
    path = tmp_path / "t.csv"
    df.to_csv(path, index=False)
    out = subprocess.run([sys.executable, str(SCRIPT), str(path)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout)


def clean_df():
    rng = np.random.default_rng(0)
    return pd.DataFrame(rng.normal(size=(100, 12)), columns=[f"x{i}" for i in range(12)])


def test_clean_is_ok(tmp_path):
    assert run(clean_df(), tmp_path)["verdict"] == "ok"


def test_finds_missing(tmp_path):
    df = clean_df()
    df.loc[[3, 7], "x0"] = np.nan
    assert run(df, tmp_path)["missing_by_column"] == {"x0": 2}


def test_finds_constant_and_duplicates(tmp_path):
    df = clean_df()
    df["x1"] = 5.0
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    r = run(df, tmp_path)
    assert r["constant_columns"] == ["x1"]
    assert r["duplicate_rows"] == 1


def test_finds_bad_scale(tmp_path):
    df = clean_df()
    df["x2"] = df["x2"] * 1_000_000
    r = run(df, tmp_path)
    assert r["largest_scale_column"] == "x2"
    assert "scales" in r["verdict"]