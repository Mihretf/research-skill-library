---
name: anomaly-detection
description: Find anomalous rows in a numeric, high-dimensional table (CSV with many columns). Use when asked to detect outliers, anomalies, fraud, or unusual records in tabular data.
---

# Anomaly detection (SVD + Marchenko–Pastur, with row-norm baseline)

## Steps
1. Run: `python .claude/skills/anomaly-detection/detect.py <file.csv> --top <N>`
   Set N to the expected number of anomalies if the user knows it, else 20.
2. Read the JSON output and report using the rules below.

## How to interpret (from this repo's experiments)
- `svd_k > 0`: there is a shared pattern among some rows that is too strong to be noise
  (it beats the Marchenko–Pastur edge). Rows in `svd_top_rows` follow that pattern.
  This is the strongest evidence: anomalies that share a pattern are SVD's strength.
- `svd_k = 0`: SVD found no pattern above the noise. Say so plainly. Do NOT invent
  an SVD result. SVD is all-or-nothing: below the edge it says nothing useful.
- `norm_top_rows` always exists: rows furthest from the centre. This catches anomalies
  that each go their own way, which SVD misses.
- Rows in `overlap` are flagged by both: report these first, as the most confident.

## Reporting rules
- Report: row indices, which detector flagged them, svd_k, and anything dropped.
- Never claim certainty: these are suspicious rows to inspect, not proven anomalies.
- If `dropped_non_numeric` is non-empty, tell the user those columns were ignored.
- If the table has fewer than ~50 rows or ~10 columns, warn that the
  Marchenko–Pastur threshold is unreliable at that size.