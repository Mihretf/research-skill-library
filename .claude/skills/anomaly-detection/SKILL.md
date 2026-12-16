---
name: anomaly-detection
description: Find anomalous rows in a numeric, high-dimensional table (CSV with many columns). Use when asked to detect outliers, anomalies, fraud, or unusual records in tabular data.
---

# Anomaly detection (v2: SVD + row norm + group similarity)

## Steps
1. Run: `python .claude/skills/anomaly-detection/detect.py <file.csv> --top <N>`
   N = the expected number of anomalies. If the user gives a number, use it.
   If not, use 20. A rough N is fine: the group detector works if N is within
   about 2x of the true count, and loses most of its power if it is 4x off.
2. Read the JSON output and decide using the rules below. Every detector always
   returns a top-N list, so a list on its own is NOT evidence. Use the strength
   signals (`svd_k`, `svd_edge_ratio`, `group_quality` vs `group_null_quality_max`,
   `norm_z_of_top_rows`) to decide which lists to trust.

## The three detectors and when to trust them
- **SVD (`svd_top_rows`)**: finds a pattern shared by many rows.
  - `svd_k > 0`: a shared pattern beats the Marchenko-Pastur noise edge. Trust `svd_top_rows`.
  - `svd_k = 0` means **no shared pattern strong enough to clear the edge. It does NOT mean
    "no anomalies".** Anomalies can still be there: a weaker shared pattern (check group),
    or rows that each go their own way (check norm).
  - `svd_edge_ratio` = top eigenvalue / edge. Near 1 (about 0.95 to 1.05) means a pattern may
    be just below the edge: check group. `weak_svd_rows` (given when k = 0) are the rows
    along that top direction; treat them as weak hints only.
- **Group (`group_top_rows`)**: finds a small group of rows pointing the same way, and works
  somewhat below the SVD edge. Compare `group_quality` with `group_null_quality_max` (the
  best group found in the same data with its rows shuffled, i.e. pure chance):
  - quality clearly above the null (about 1.3x or more): a real group. Trust `group_top_rows`,
    even when `svd_k = 0`.
  - quality about equal to the null: no group. Ignore `group_top_rows`.
- **Norm (`norm_top_rows`, `norm_z_of_top_rows`)**: rows far from the centre, whatever their
  direction. This is the detector for anomalies that do NOT share a pattern. Judge rows by
  their robust z-score:
  - z >= 4: strong. In ~1000 rows of pure noise this almost never happens.
  - z 3.5 to 4: likely. Pure noise gives about 1 such row per 1000.
  - z 3 to 3.5: possible only. Pure noise gives 0 to 7 such rows per 1000.
  - z < 3: not evidence on its own.

## Deciding the final rows
1. If SVD (k > 0) or group (quality clearly above null) found a shared group, report that
   group. Rows flagged by both are the most confident.
2. Otherwise, report norm rows with z >= 3.5, and mention 3 to 3.5 rows as possible.
3. If nothing passes these rules, say so plainly, and say which kinds of anomaly were checked.
4. Report which detector(s) flagged each row (`flagged_by`).

## Reporting rules
- Report every data change from the output: `dropped_non_numeric_columns`,
  `dropped_rows_with_missing` (row numbers) and `dropped_constant_columns`. Never hide them.
- Never claim certainty: these are suspicious rows to inspect, not proven anomalies.
- If the table has fewer than ~50 rows or ~10 columns, warn that the thresholds are
  unreliable at that size. If `group_skipped` is set, say the group check didn't run.
