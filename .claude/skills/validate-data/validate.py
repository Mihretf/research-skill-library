import argparse
import json
import pandas as pd


def main():
    p = argparse.ArgumentParser(description="Check a CSV is fit for numeric analysis.")
    p.add_argument("csv")
    p.add_argument("--min-rows", type=int, default=50)
    p.add_argument("--min-cols", type=int, default=10)
    args = p.parse_args()

    df = pd.read_csv(args.csv)
    num = df.select_dtypes(include="number")

    missing = {c: int(v) for c, v in df.isna().sum().items() if v > 0}
    non_numeric = [c for c in df.columns if c not in num.columns]
    constant = [c for c in num.columns if num[c].nunique(dropna=True) <= 1]
    dup_rows = int(df.duplicated().sum())
    too_small = num.shape[0] < args.min_rows or num.shape[1] < args.min_cols

    problems = []
    if missing: problems.append("missing values")
    if non_numeric: problems.append("non-numeric columns")
    if constant: problems.append("constant columns")
    if dup_rows: problems.append("duplicate rows")
    if too_small: problems.append("table too small for Marchenko-Pastur threshold")

    out = {
        "n_rows": int(df.shape[0]),
        "n_cols": int(df.shape[1]),
        "numeric_cols": int(num.shape[1]),
        "missing_by_column": missing,
        "non_numeric_columns": non_numeric,
        "constant_columns": constant,
        "duplicate_rows": dup_rows,
        "too_small": too_small,
        "verdict": "ok" if not problems else "issues: " + ", ".join(problems),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()