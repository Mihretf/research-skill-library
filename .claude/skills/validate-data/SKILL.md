---
name: validate-data
description: Check a CSV for missing values, non-numeric or constant columns, duplicate rows, and too-small size before any numeric analysis. Use before anomaly detection, ICA, or any statistics on tabular data.
---

# Validate data

1. Run: `python .claude/skills/validate-data/validate.py <file.csv>`
2. Report the verdict and every issue found, with column names.
3. Fixes (tell the user what you did, never do it silently):
   - missing values: Never drop rows that have missing values before anomaly detection, because the anomalies may be in them. Fill each missing cell with its column median, and report which rows were filled.
   - non-numeric columns: exclude from numeric analysis and list them
   - constant columns: drop them (they carry no information and break standardising)
   - duplicate rows: report the count; ask before removing
   - too_small: warn that random-matrix thresholds are unreliable at this size
4. Only then continue to the analysis the user asked for.